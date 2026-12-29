#include <transphorm/module_reader.h>

#include <inphorm/phys_reg_set.h>

#include <platphorm/flat_map.h>
#include <platphorm/fnv1a.h>         // dumpText: section and record hashes
#include <platphorm/profile_scope.h>

#include <transphorm/build_settings.h>             // buildSettingsSummary: dumpText
#include <transphorm/callable_registry.h>          // CallableInfo: applyCallableFacts
#include <transphorm/compile_context.h>
#include <transphorm/compile_timing.h>             // Probe: shared payload type resolution
#include <transphorm/comptime_arena.h>
#include <transphorm/inline_debug.h>               // [transport] attach trace
#include <transphorm/ir_serialization.h>
#include <transphorm/module_debug.h>
#include <transphorm/op_registry.h>   // renderInstr: dumpText's bodies
#include <transphorm/phorm_flags.h>   // kLazyIrVerify
#include <transphorm/pmod_file.h>         // PmodReadFile: every pmod read from disk
#include <transphorm/use_tally.h>         // import-use: record each imported template AST

#include <cstring>
#include <cstdio>
#include <sstream>
#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

void applyCallableFacts(CallableInfo& ci, const ModuleInterface::FunctionSig& fn) {
    const uint16_t flags = fn.flags;
    ci.noReturn = noReturnFromFlags(flags);
    ci.noDiscard = (flags & FN_NO_DISCARD) != 0;
    if (flags & FN_SYNTHESIZED) ci.synthesized = true;
    if (flags & FN_INSTANTIATION) ci.instantiation = true;
    if (flags & FN_MOVES_OWNING_ARGS) ci.movesOwningArgs = true;
    if (fn.borrow.known) ci.borrowFacts = fn.borrow;
}

void applyBackendFacts(CallableInfo& ci, uint16_t flags, const StackSummary& stack) {
    ci.purity = static_cast<CallableInfo::Purity>(purityFromFlags(flags));
    ci.alwaysTerminates = terminatesFromFlags(flags);
    ci.inertForActors = ci.inertInImage = (flags & FN_INERT_FOR_ACTORS) != 0;
    if (stack.known) ci.stackSummary = stack;
}

TypeInfo::Signature importedSignature(const TypeRegistry& types,
                                      const ModuleInterface::FunctionSig& fn) {
    TypeInfo::Signature sig;
    sig.push_back(fn.returnType);
    for (const auto& [pname, ptype] : fn.params) { (void)pname; sig.push_back(ptype); }
    types.closeNullarySignature(sig);
    return sig;
}

// INFIX is encoded as "no fixity bit set", the default for binary operators.
static Fixity fixityFromFlags(uint16_t flags) {
    if (flags & FN_OP_PREFIX)  return Fixity::PREFIX;
    if (flags & FN_OP_POSTFIX) return Fixity::POSTFIX;
    if (flags & FN_OP_INDEX)   return Fixity::INDEX;
    return Fixity::INFIX;
}

CallableInfo* registerImportedCallable(CallableRegistry& callables,
                                       const ModuleInterface::FunctionSig& fn,
                                       ISymbol defaultModule) {
    ISymbol regModule = fn.sourceModule.empty() ? defaultModule : fn.sourceModule;
    TypeInfo::Signature sig = importedSignature(callables.types(), fn);
    CallableInfo* ci;
    if (fn.flags & FN_FOREIGN_SITE) {
        // A `F(addr)` cast in the imported module. Re-register it here as a
        // late-bound NATIVE so it gets a funcId in THIS registry -- the one
        // that will run it. The module's own funcId was never transferable;
        // that is why the cast reaches its site by name.
        ci = callables.registerLateBoundNative(fn.name, std::move(sig), regModule);
        if (ci) ci->isForeignBindSite = true;
    } else if (fn.flags & FN_SPECIALIZATION) {
        ci = callables.registerUnlisted(fn.name, std::move(sig), regModule, fn.mangledName,
                                        (fn.flags & FN_OPERATOR) != 0, fixityFromFlags(fn.flags));
    } else if (fn.flags & FN_OPERATOR) {
        // Under the mangled name the module recorded, never one re-derived from the lexeme and the
        // signature: a charging version (`[]@Array<json.JsonMember>@size_t$actor`) shares its plain
        // operator's lexeme and signature, so the derived name was the plain one, and the served
        // version's entry -- its borrow facts with it -- registered over nothing of its own. The body
        // then linked to a bare callable with no facts, and a charging build that wrote it failed
        // ("exportBorrowFacts: no borrow facts"), whenever that compile served the version from an
        // image rather than building it.
        ci = callables.registerOperator(fn.name, fixityFromFlags(fn.flags), std::move(sig), regModule,
                                        fn.mangledName);
    } else {
        ci = callables.registerFunction(fn.name, std::move(sig), regModule, fn.mangledName);
    }
    // Restore the facts the module's front end inferred about it. Those of its backend come with a
    // served body, or with ModuleLoader::applyImportedFacts when this compile's backend starts:
    // THAT is what the .pmod round-trip buys: a consumer has no body for most of these, so
    // without the flags every imported function -- i.e. all of std -- reads
    // back NEITHER and the consumers do nothing exactly where the surviving
    // calls are.
    if (ci) applyCallableFacts(*ci, fn);
    return ci;
}

ModuleReader::ModuleReader(CompileContext& ctx)
    : ctx_(ctx), callables_(ctx.callables), types_(ctx.types) {}

// ============================================================================
// The pmod byte cache: whole pmod files, for ModuleReader::open.
//
// Keyed by the path the loader hands us (already abs-normalised by findModule).
// A write primes it (primePmodCache) so the load that follows reads memory.
//
// OWNED BY THE COMPILE SESSION: one map shared by every thread, emptied when the
// last CompileSession closes (ModuleLoader::closeSession), so no compile-pool thread
// keeps every pmod it read or wrote for the life of the process. Values are
// shared_ptr so a reader keeps its bytes valid
// while another thread primes a newer image for the same path.
//
// Header reads (readSourceHash & co.) do not come through here: they read only the
// bytes they need from the file (readPmodFileHeader, readPmodRange).
// ============================================================================
using PmodBytes = std::shared_ptr<const std::vector<uint8_t>>;

struct PmodCache {
    std::mutex mu;
    std::unordered_map<std::string, PmodBytes> files;
};

// Never destroyed: it is emptied by the session, and a static would be torn down
// in an order relative to the store's Runtimes that nothing fixes.
static PmodCache& pmodCache() {
    static PmodCache* cache = new PmodCache();
    return *cache;
}

// Load `path` from disk (or the cache). Null if the file is unreadable.
static PmodBytes loadPmodFromCache(const std::string& path) {
    PROFILE("ModuleReader::pmodCacheFetch");
    PmodCache& cache = pmodCache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.files.find(path);
        if (it != cache.files.end()) return it->second;
    }
    // Read outside the lock: a disk read must not serialize every other thread's hits.
    PmodReadFile file(path);
    if (!file.ok()) return nullptr;
    const int64_t sz = file.size();
    if (sz < 0) return nullptr;
    auto bytes = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(sz));
    if (sz > 0 && !file.read(0, bytes->data(), static_cast<size_t>(sz))) return nullptr;
    std::lock_guard<std::mutex> lk(cache.mu);
    // Another thread may have read or primed it meanwhile; theirs stands.
    auto [it, inserted] = cache.files.emplace(path, std::move(bytes));
    return it->second;
}

// The fixed-size header at the start of a pmod, straight from the file. False when
// the file is unreadable, too short, or not a pmod.
static bool readPmodFileHeader(const PmodReadFile& file, PmodHeader& out) {
    if (!file.read(0, &out, sizeof(PmodHeader))) return false;
    return std::memcmp(out.magic, PMOD_MAGIC, 4) == 0;
}

static bool readPmodFileHeader(const std::string& path, PmodHeader& out) {
    PmodReadFile file(path);
    return file.ok() && readPmodFileHeader(file, out);
}

// `len` bytes at `off` from the file. False on a short read.
static bool readPmodRange(const PmodReadFile& file, size_t off, size_t len, std::vector<uint8_t>& out) {
    out.resize(len);
    return len == 0 || file.read(off, out.data(), len);
}

// Validate header magic + return the PmodHeader copy. nullptr on bad data.
static const PmodHeader* readPmodHeader(const std::vector<uint8_t>& bytes) {
    if (bytes.size() < sizeof(PmodHeader)) return nullptr;
    const auto* h = reinterpret_cast<const PmodHeader*>(bytes.data());
    if (std::memcmp(h->magic, PMOD_MAGIC, 4) != 0) return nullptr;
    return h;
}

void ModuleReader::clearPmodCache() {
    PmodCache& cache = pmodCache();
    std::unordered_map<std::string, PmodBytes> doomed;
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        doomed.swap(cache.files);
    }
}

void ModuleReader::primePmodCache(const std::string& path, std::vector<uint8_t> bytes) {
    PmodCache& cache = pmodCache();
    auto shared = std::make_shared<const std::vector<uint8_t>>(std::move(bytes));
    std::lock_guard<std::mutex> lk(cache.mu);
    cache.files[path] = std::move(shared);
}

uint64_t ModuleReader::readSourceHash(const std::filesystem::path& path) {
    PROFILE("ModuleReader::readSourceHash");
    PmodHeader h;
    return readPmodFileHeader(path.string(), h) ? h.sourceHash : 0;
}

uint64_t ModuleReader::readCompilerHash(const std::filesystem::path& path) {
    PROFILE("ModuleReader::readCompilerHash");
    PmodHeader h;
    return readPmodFileHeader(path.string(), h) ? h.compilerHash : 0;
}

bool ModuleReader::readFreshnessHashes(const std::filesystem::path& path, uint64_t& compilerHash,
                                       uint64_t& settingsHash, uint64_t& sourceHash) {
    PmodHeader h;
    const bool ok = readPmodFileHeader(path.string(), h);
    compilerHash = ok ? h.compilerHash : 0;
    settingsHash = ok ? h.settingsHash : 0;
    sourceHash = ok ? h.sourceHash : 0;
    return ok;
}

uint64_t ModuleReader::readInterfaceHash(const std::filesystem::path& path) {
    PROFILE("ModuleReader::readInterfaceHash");
    PmodHeader h;
    return readPmodFileHeader(path.string(), h) ? h.interfaceHash : 0;
}

bool ModuleReader::readHeaderHashes(const std::vector<uint8_t>& bytes, uint64_t& srcHash,
                                    uint64_t& ifaceHash, uint64_t& factsHash) {
    const auto* h = readPmodHeader(bytes);
    if (!h) return false;
    srcHash = h->sourceHash;
    ifaceHash = h->interfaceHash;
    factsHash = h->factsHash;
    return true;
}

// The entry for section `type` in the pmod `file`, from its header and section table only.
static bool findFileSection(const PmodReadFile& file, uint32_t type, SectionEntry& out) {
    PmodHeader header;
    if (!readPmodFileHeader(file, header)) return false;
    std::vector<uint8_t> tableBytes;
    if (!readPmodRange(file, sizeof(PmodHeader), header.sectionCount * sizeof(SectionEntry), tableBytes))
        return false;
    const auto* sections = reinterpret_cast<const SectionEntry*>(tableBytes.data());
    for (uint32_t i = 0; i < header.sectionCount; ++i)
        if (sections[i].type == type) {
            out = sections[i];
            return true;
        }
    return false;
}

bool ModuleReader::isStaticLibrary(const std::filesystem::path& path) {
    PmodReadFile file(path);
    SectionEntry entry;
    return file.ok() && findFileSection(file, SECTION_STATIC_LIBRARY, entry);
}

bool ModuleReader::readSection(const std::filesystem::path& path, uint32_t type,
                               std::vector<uint8_t>& bytes) {
    PmodReadFile file(path);
    SectionEntry entry;
    if (!file.ok() || !findFileSection(file, type, entry)) return false;
    return readPmodRange(file, entry.offset, entry.size, bytes);
}

std::vector<ModuleDepHash> ModuleReader::readDependencyHashes(const std::filesystem::path& path) {
    PROFILE("ModuleReader::readDependencyHashes");
    std::vector<ModuleDepHash> result;

    // Only the four pieces this needs, read from the file: the header, the section
    // table, the interface strings and the dependency table. A whole pmod is not.
    PmodReadFile file(path);
    if (!file.ok()) return result;
    PmodHeader header;
    if (!readPmodFileHeader(file, header)) return result;
    // The string ids below index the file's string table. A MODULE_SYMBOL_STRINGS image has
    // none (its ids are process ISymbol indices), and only an in-memory spec payload is one --
    // so one on disk is a broken invariant, not a module to read.
    if (header.flags & MODULE_SYMBOL_STRINGS)
        throw std::runtime_error("readDependencyHashes: '" + path.string() +
                                 "' is a symbol-string image, which never belongs on disk");

    // Section table immediately follows the header.
    std::vector<uint8_t> tableBytes;
    if (!readPmodRange(file, sizeof(PmodHeader), header.sectionCount * sizeof(SectionEntry), tableBytes))
        return result;
    const auto* sections = reinterpret_cast<const SectionEntry*>(tableBytes.data());

    const SectionEntry* stringSec = nullptr;
    const SectionEntry* depSec = nullptr;
    for (uint32_t i = 0; i < header.sectionCount; ++i) {
        if (sections[i].type == SECTION_INTERFACE_STRINGS) stringSec = &sections[i];
        if (sections[i].type == SECTION_DEPENDENCIES)      depSec    = &sections[i];
    }
    if (!depSec || !stringSec) return result;

    std::vector<uint8_t> strBytes, depBytes;
    if (!readPmodRange(file, stringSec->offset, stringSec->size, strBytes)) return result;
    if (!readPmodRange(file, depSec->offset, depSec->size, depBytes)) return result;
    return parseDependencyHashes(strBytes.data(), strBytes.size(), depBytes.data(), depBytes.size());
}

std::vector<ModuleDepHash> ModuleReader::dependencyHashes() const {
    if (header_.flags & MODULE_SYMBOL_STRINGS)
        throw std::runtime_error("dependencyHashes: a symbol-string image records no dependency table");
    const SectionEntry* stringSec = findSection(SECTION_INTERFACE_STRINGS);
    const SectionEntry* depSec = findSection(SECTION_DEPENDENCIES);
    if (!depSec) return {};   // no dependencies is valid
    if (!stringSec || stringSec->offset + stringSec->size > size_ || depSec->offset + depSec->size > size_)
        throw std::runtime_error("dependencyHashes: the open image's dependency table is out of bounds");
    return parseDependencyHashes(base_ + stringSec->offset, stringSec->size,
                                 base_ + depSec->offset, depSec->size);
}

std::vector<ModuleDepHash> ModuleReader::parseDependencyHashes(const uint8_t* strBytes, size_t strSize,
                                                               const uint8_t* depBytes, size_t depSize) {
    std::vector<ModuleDepHash> result;
    // Offsets below are within each section's own bytes.
    auto strIn = [&](size_t off, size_t len) { return off + len <= strSize; };
    auto depIn = [&](size_t off, size_t len) { return off + len <= depSize; };

    if (!strIn(0, sizeof(StringTableHeader))) return result;
    const auto* strHeader = reinterpret_cast<const StringTableHeader*>(strBytes);

    const size_t strEntriesOff = sizeof(StringTableHeader);
    if (!strIn(strEntriesOff, strHeader->count * sizeof(StringEntry))) return result;
    const auto* strEntries = reinterpret_cast<const StringEntry*>(strBytes + strEntriesOff);

    const size_t strDataOff = strEntriesOff + strHeader->count * sizeof(StringEntry);
    if (!strIn(strDataOff, strHeader->dataSize)) return result;
    const char* strData = reinterpret_cast<const char*>(strBytes + strDataOff);

    if (!depIn(0, sizeof(DependencyTableHeader))) return result;
    const auto* depHeader = reinterpret_cast<const DependencyTableHeader*>(depBytes);

    const size_t depEntriesOff = sizeof(DependencyTableHeader);
    if (!depIn(depEntriesOff, depHeader->count * sizeof(DependencyEntry))) return result;
    const auto* depEntries = reinterpret_cast<const DependencyEntry*>(depBytes + depEntriesOff);

    result.reserve(depHeader->count);
    for (uint32_t i = 0; i < depHeader->count; ++i) {
        ModuleDepHash dh;
        if (depEntries[i].moduleNameStringId < strHeader->count) {
            const auto& se = strEntries[depEntries[i].moduleNameStringId];
            dh.name = ISymbol::intern(strData + se.offset, se.length);
        }
        dh.hash = depEntries[i].expectedHash;
        dh.interfaceHash = depEntries[i].depInterfaceHash;
        dh.factsHash = depEntries[i].depFactsHash;
        dh.ranAtComptime = (depEntries[i].flags & DEP_RAN_AT_COMPTIME) != 0;
        result.push_back(dh);
    }
    return result;
}

const SectionEntry* ModuleReader::findSection(SectionType type) const {
    for (const auto& se : sections_) {
        if (se.type == static_cast<uint32_t>(type)) {
            return &se;
        }
    }
    return nullptr;
}

bool ModuleReader::sectionInBounds(const SectionEntry* sec, const char* what) {
    if (sec->offset + sec->size <= size_) return true;
    error_ = std::string(what) + " extends past end of file";
    PMOD_LOG("ERROR: " << error_);
    return false;
}

bool ModuleReader::open(const std::string& path) {
    PROFILE("ModuleReader::open");
    PMOD_LOG("=== ModuleReader::open() from " << path << " ===");

    // Route through the session's byte cache. First open of a path reads from
    // disk, populates the cache, and copies into fileData_; later opens in the
    // same session copy from the cache, which is what a transitive collectDeps walk
    // revisiting the same pmod from several roots needs. A write primes the entry
    // with the image it just wrote.
    PmodBytes cached = loadPmodFromCache(path);
    if (!cached) {
        error_ = "Cannot open file: " + path;
        PMOD_LOG("ERROR: " << error_);
        return false;
    }
    PMOD_LOG("File size: " << cached->size() << " bytes");

    if (cached->size() < sizeof(PmodHeader)) {
        error_ = "File too small to be a valid module";
        PMOD_LOG("ERROR: " << error_);
        return false;
    }

    fileData_ = *cached;
    base_ = fileData_.data();   // view backs onto the owning copy
    size_ = fileData_.size();

    if (!parseImage()) return false;
    PMOD_LOG("Header loaded successfully");
    return true;
}

// The image bound at base_ / size_ (known to hold a header), parsed: the header validated and
// kept, the section table read, the strings and the header's identity bound. Shared by both
// open paths.
bool ModuleReader::parseImage() {
    // Validate header
    std::memcpy(&header_, base_, sizeof(PmodHeader));

    PMOD_LOG("Header: magic=" << std::string(header_.magic, 4)
             << " version=" << (int)header_.majorVersion << "." << (int)header_.minorVersion
             << " sectionCount=" << header_.sectionCount);

    if (std::memcmp(header_.magic, PMOD_MAGIC, 4) != 0) {
        error_ = "Invalid magic number - not a Phorm module";
        PMOD_LOG("ERROR: " << error_);
        return false;
    }

    if (header_.majorVersion != PMOD_VERSION_MAJOR) {
        error_ = "Incompatible module version";
        PMOD_LOG("ERROR: " << error_);
        return false;
    }

    // Read section table
    readPos_ = sizeof(PmodHeader);
    sections_.reserve(header_.sectionCount);
    for (uint32_t i = 0; i < header_.sectionCount; i++) {
        SectionEntry se;
        if (!read(se)) return false;
        PMOD_LOG("  Section[" << i << "]: type=" << se.type
                 << " offset=" << se.offset << " size=" << se.size);
        sections_.push_back(se);
    }

    // Load strings first (needed for everything else)
    if (!loadStrings()) return false;

    if (!bindHeader()) return false;

    irIndexLoaded_ = false;   // fresh image: force ensureIRIndexLoaded to reload
    headerLoaded_ = true;
    return true;
}

// The header's identity, shared by both open paths. The AST source id is set
// before bindSharedTypes, which can already decode AST (a buffer's size expr).
bool ModuleReader::bindHeader() {
    moduleName_ = getString(header_.moduleNameStringId);
    PMOD_LOG("Module name: '" << moduleName_.c_str() << "'");
    sourceHash_ = header_.sourceHash;
    flags_ = header_.flags;
    astCtx_.sourceId = SourceLocation::moduleSourceId(moduleName_);
    return bindSharedTypes();
}

bool ModuleReader::openView(const uint8_t* data, size_t size) {
    PROFILE("ModuleReader::openView");
    // Open a module image by binding a NON-OWNING view over caller-owned bytes -- zero copy, no
    // fileData_. The caller MUST keep the bytes alive for the reader's lifetime (a same-scope
    // buffer, a persistent field that outlives the reader, or PerModule's stable byte home).
    // fileData() is NOT valid after openView. This is the sole open-from-bytes entry; open() is
    // the disk path (it copies the cache bytes into fileData_ so fileData() can serve them).
    if (size < sizeof(PmodHeader)) {
        error_ = "Buffer too small to be a valid module";
        return false;
    }
    base_ = data;
    size_ = size;
    return parseImage();
}

bool ModuleReader::bindSharedTypes() {
    typeDict_ = nullptr;
    dictToLocal_.clear();
    localToDict_.clear();
    if (!(header_.flags & MODULE_SHARED_TYPES)) return true;
    // A dictionary entry's strings are ISymbol indices.
    if (!(header_.flags & MODULE_SYMBOL_STRINGS)) {
        error_ = "Shared-types image without symbol strings";
        return false;
    }
    typeDict_ = &PayloadTypeDict::session();
    return true;
}

// Read one StringTable section and APPEND its strings to strings_, so ids stay
// contiguous across the interface + internal partitions. Each section's
// entry offsets are relative to its own data blob (writeStringSlice), so it reads
// standalone. `required` distinguishes the interface section (must exist) from the
// internal one (absent in an interface-only pmod).
bool ModuleReader::loadStringSection(uint32_t sectionType, bool required) {
    auto* sec = findSection(static_cast<SectionType>(sectionType));
    if (!sec) {
        if (required) {
            error_ = "Missing interface string table section";
            PMOD_LOG("ERROR: " << error_);
            return false;
        }
        return true;  // internal partition optional (interface-only pmod)
    }
    if (!sectionInBounds(sec, "String table")) return false;
    readPos_ = sec->offset;

    StringTableHeader stringHeader;
    if (!read(stringHeader)) return false;
    PMOD_LOG("  section=" << sectionType << " count=" << stringHeader.count
             << " dataSize=" << stringHeader.dataSize << " (base id " << strings_.size() << ")");

    std::vector<StringEntry> entries(stringHeader.count);
    for (uint32_t i = 0; i < stringHeader.count; i++) {
        if (!read(entries[i])) return false;
    }
    size_t stringDataStart = readPos_;

    strings_.reserve(strings_.size() + stringHeader.count);
    for (uint32_t i = 0; i < stringHeader.count; i++) {
        size_t strOffset = stringDataStart + entries[i].offset;
        if (strOffset + entries[i].length > size_) {
            error_ = "String data extends past end of file";
            PMOD_LOG("ERROR: " << error_);
            return false;
        }
        const char* strData = reinterpret_cast<const char*>(base_ + strOffset);
        strings_.push_back(ISymbol::intern(strData, entries[i].length));
    }
    return true;
}

bool ModuleReader::loadStrings() {   // interface string partition (ids [0..N))
    if (stringsLoaded_) return true;
    PROFILE("ModuleReader::loadStrings");
    PMOD_LOG("--- loadStrings (interface) ---");
    if (!loadStringSection(SECTION_INTERFACE_STRINGS, /*required=*/true)) return false;
    stringsLoaded_ = true;
    PMOD_LOG("  Loaded " << strings_.size() << " interface strings");
    return true;
}

bool ModuleReader::loadInternalStrings() {   // internal partition (ids [N..M)); loadIR
    if (internalStringsLoaded_) return true;
    if (!stringsLoaded_ && !loadStrings()) return false;
    PROFILE("ModuleReader::loadInternalStrings");
    PMOD_LOG("--- loadInternalStrings ---");
    if (!loadStringSection(SECTION_INTERNAL_STRINGS, /*required=*/false)) return false;
    internalStringsLoaded_ = true;
    PMOD_LOG("  string table now " << strings_.size() << " total");
    return true;
}

// Read one TypeTable section, APPENDING its entries to shape_.typeEntries/customTypes_
// (ids stay contiguous across the interface + internal partitions), then
// re-run the multi-round dependency resolution over the FULL array. The resolution
// is idempotent (already-finalized types are skipped), so the interface pass
// resolves the interface types and a later internal pass resolves the internal
// tail against them. A missing section just means no types in that partition.
bool ModuleReader::loadTypeSection(uint32_t sectionType, bool /*required*/) {
    bool present = false;
    if (!decodeTypeSection(sectionType, present)) return false;
    if (!present) return true;   // missing section: nothing to resolve
    if (typesOnDemand_) return true;   // resolveEntryTypeId resolves each closure as it is reached
    return resolveTypeSection();
}

void ModuleReader::resolveTypeClosure(uint32_t idx) {
    std::vector<uint32_t> closure;
    std::vector<bool> scope(customTypes_.size(), false);
    auto reach = [&](uint32_t id) {
        if (isNamedTypeId(id) || isBuiltinTypeId(id)) return;
        const uint32_t i = id - FIRST_CUSTOM_TYPE;
        if (i >= customTypes_.size() || scope[i] || customTypes_[i] || shape_.typeEntries[i].settled) return;
        if (i < resolving_.size() && resolving_[i]) return;   // an enclosing closure resolves it
        scope[i] = true;
        closure.push_back(i);
    };
    reach(FIRST_CUSTOM_TYPE + idx);
    for (size_t k = 0; k < closure.size(); ++k) {   // grows as reach finds new entries
        const StoredTypeEntry& s = shape_.typeEntries[closure[k]];
        reach(s.entry.baseTypeId);
        for (const auto& f : s.fields) reach(f.typeId);
        for (const auto& a : s.aliases) reach(a.typeId);
        for (const auto& g : s.genericArgs) reach(g.typeId);
    }
    if (resolving_.size() < customTypes_.size()) resolving_.resize(customTypes_.size(), false);
    for (uint32_t i : closure) resolving_[i] = true;
    bool ok = false;
    try {
        ok = resolveTypeEntries(closure, &scope);
    } catch (...) {
        for (uint32_t i : closure) resolving_[i] = false;
        throw;
    }
    for (uint32_t i : closure) {
        resolving_[i] = false;
        if (customTypes_[i]) shape_.typeEntries[i].settled = true;
    }
    if (!ok) throw std::runtime_error("ModuleReader: resolving '" + std::string(moduleName_.c_str())
        + "' types on demand: " + error_);
}

// Decode one TypeTable section, APPENDING its raw entries to shape_.typeEntries (and growing
// customTypes_ with nullptr placeholders). Registry-free -- no resolveTypeId, no struct
// registration. `present` reports whether the section existed; the appended range is recorded in
// typeDecodeBase_/typeDecodeCount_ for resolveTypeSection's forward-register pass.
bool ModuleReader::decodeTypeSection(uint32_t sectionType, bool& present) {
    present = false;
    auto* sec = findSection(static_cast<SectionType>(sectionType));
    if (!sec) return true;
    present = true;

    if (!sectionInBounds(sec, "Type table")) return false;

    readPos_ = sec->offset;

    TypeTableHeader typeHeader;
    if (!read(typeHeader)) return false;

    const size_t base = customTypes_.size();   // this section's ids start here
    typeDecodeBase_ = base;
    typeDecodeCount_ = typeHeader.count;
    PMOD_LOG("  section=" << sectionType << " count=" << typeHeader.count
             << " (base id " << base << ")");

    // Multi-round type loading to handle inter-type dependencies.
    // Pass 1: Read all binary data and forward-register structs so that
    //         pointer/buffer types referencing them can resolve.
    // Pass 2: Unified multi-round resolution — all types (structs, enums,
    //         pointers, etc.) defer until their dependencies are fully
    //         resolved.  This ensures e.g. an enum gets correct payload
    //         sizes even when payloads are structs defined later in the file.

    shape_.typeEntries.resize(base + typeHeader.count);
    customTypes_.resize(base + typeHeader.count, nullptr);

    // Pass 1a -- DECODE: read every entry's binary into the shape. Registry-free (this is the core of
    // parseInterfaceShape). Kept separate from the struct forward-register below so the decode holds
    // no TypeInfo* / touches no registry: this loop is the parse half, the rest the resolve half.
    for (uint32_t j = 0; j < typeHeader.count; j++) {
        uint32_t i = static_cast<uint32_t>(base) + j;
        auto& stored = shape_.typeEntries[i];
        if (!read(stored.entry)) return false;

        PMOD_LOG("  Type[" << i << "]: '" << getString(stored.entry.nameStringId).c_str()
                 << "' kind=" << (int)stored.entry.kind << " fieldCount=" << stored.entry.fieldCount
                 << " baseTypeId=" << stored.entry.baseTypeId
                 << " srcModule='" << getString(stored.entry.sourceModuleStringId).c_str() << "'"
                 << " genericBase='" << getString(stored.entry.genericBaseStringId).c_str() << "'");

        stored.fields.resize(stored.entry.fieldCount);
        for (uint16_t f = 0; f < stored.entry.fieldCount; f++) {
            if (!read(stored.fields[f])) return false;
            PMOD_LOG("    field[" << f << "]: '" << getString(stored.fields[f].nameStringId).c_str()
                     << "' typeId=" << stored.fields[f].typeId);
        }

        stored.aliases.resize(stored.entry.aliasCount);
        for (uint16_t a = 0; a < stored.entry.aliasCount; a++) {
            if (!read(stored.aliases[a])) return false;
            PMOD_LOG("    alias[" << a << "]: '" << getString(stored.aliases[a].nameStringId).c_str()
                     << "' typeId=" << stored.aliases[a].typeId);
        }

        stored.genericArgs.resize(stored.entry.genericArgCount);
        for (uint16_t g = 0; g < stored.entry.genericArgCount; g++) {
            if (!read(stored.genericArgs[g])) return false;
            PMOD_LOG("    genericArg[" << g << "]: typeId=" << stored.genericArgs[g].typeId);
        }

        // The buffer-length expression blob, last in the trailer (module_format.h
        // TypeEntry). Copied out rather than deserialized: this decode is
        // registry-free by contract.
        if (stored.entry.bufferSizeExprBlobSize > 0) {
            if (readPos_ + stored.entry.bufferSizeExprBlobSize > size_) {
                error_ = "Buffer size expression blob extends past end of file";
                PMOD_LOG("ERROR: " << error_);
                return false;
            }
            stored.bufferSizeExprBlob.assign(
                base_ + readPos_, base_ + readPos_ + stored.entry.bufferSizeExprBlobSize);
            readPos_ += stored.entry.bufferSizeExprBlobSize;
            PMOD_LOG("    bufferSizeExprBlob: " << stored.entry.bufferSizeExprBlobSize << " bytes");
        }
    }

    return true;
}

// Resolve already-decoded shape_ type entries into types_/customTypes_: forward-register this
// section's structs (Pass 1b, over the range decodeTypeSection recorded), then run the whole-array
// multi-round dependency resolution (Pass 2). Pass 2 is idempotent -- re-runnable as later type
// partitions append -- so it needs no range and a cache can call resolve on a whole shape.
bool ModuleReader::resolveTypeSection() {
    std::vector<uint32_t> section(typeDecodeCount_);
    for (uint32_t j = 0; j < typeDecodeCount_; j++) section[j] = static_cast<uint32_t>(typeDecodeBase_) + j;
    return resolveTypeEntries(section, nullptr);
}

// Is entry `i` one this resolve covers: every entry without a `scope`, else only the marked ones.
bool typeEntryInScope(const std::vector<bool>* scope, uint32_t i) {
    return !scope || (i < scope->size() && (*scope)[i]);
}

// Pass 1b over `forwardRegister`, then Pass 2 over every unfinalized entry -- or, with a `scope`,
// only the entries it marks (a served image's per-type closure, resolveTypeClosure).
bool ModuleReader::resolveTypeEntries(const std::vector<uint32_t>& forwardRegister,
                                      const std::vector<bool>* scope) {
    forwardRegisterStructs(forwardRegister);

    // Pass 2: unified multi-round resolution for ALL types.
    //         Structs were forward-registered in Pass 1 (for self-referential
    //         pointer types), but need finalization here.  Every type defers
    //         until its dependencies are fully resolved (exist AND have correct
    //         sizes).  This ensures e.g. an enum with a struct payload gets the
    //         right size, and a struct with an enum field does too.
    std::vector<bool> finalized = initialFinalizedFlags();

    for (int round = 0; round < 20; round++) {
        uint32_t resolved = 0;
        if (!resolveTypeEntryRound(scope, finalized, resolved)) return false;
        if (resolved == 0) break; // no progress -- avoid infinite loop
    }

    // An expression-length buffer that never resolved is LOUD, unlike the silent
    // give-up the loop does for every other kind. The difference is what the two
    // failures cost: an unresolved struct leaves a null the next lookup reports,
    // whereas this one would leave a buffer sized 0 that looks like a legitimate
    // empty buffer, and the first thing written through it corrupts the frame.
    for (uint32_t i = 0; i < customTypes_.size(); i++) {
        if (finalized[i] || !typeEntryInScope(scope, i) || shape_.typeEntries[i].bufferSizeExprBlob.empty()) continue;
        error_ = "Buffer length expression for type '"
               + std::string(getString(shape_.typeEntries[i].entry.nameStringId).c_str())
               + "' names a type that never resolved while loading module '"
               + std::string(moduleName_.c_str()) + "'";
        PMOD_LOG("ERROR: " << error_);
        return false;
    }

    PMOD_LOG("  type table now " << customTypes_.size() << " total");
    return true;
}

void ModuleReader::forwardRegisterStructs(const std::vector<uint32_t>& forwardRegister) {
    // Pass 1b -- RESOLVE (forward-register): register structs into `types_` so self-referential /
    // pointer / buffer types can resolve in Pass 2. Reads only the already-decoded shape.
    for (uint32_t i : forwardRegister) {
        auto& stored = shape_.typeEntries[i];
        if (stored.settled) continue;
        if (static_cast<TypeEntryKind>(stored.entry.kind) == TEK_STRUCT) {
            ISymbol structName = getString(stored.entry.nameStringId);
            ISymbol sourceModule = getString(stored.entry.sourceModuleStringId);
            // Check if this struct already exists under its source module
            auto existing = types_.get(structName, sourceModule);
            if (existing) {
                customTypes_[i] = existing;
                PMOD_LOG("    -> reused existing struct: '"
                         << customTypes_[i]->name.c_str() << "' module='"
                         << sourceModule.c_str() << "'");
            } else {
                customTypes_[i] = types_.registerStruct(
                    structName.c_str(), sourceModule, getString(stored.entry.genericBaseStringId));
                PMOD_LOG("    -> forward-registered struct: '"
                         << customTypes_[i]->name.c_str() << "' module='"
                         << sourceModule.c_str() << "'");
            }
        }
    }
}

// canResolve: does the type *exist* (registered or forward-registered)?
// For pointer entries whose own entry isn't created yet, check
// if the BASE type exists -- pointers are always 8 bytes regardless.
bool ModuleReader::canResolveTypeId(uint32_t typeId) const {
    if (isNamedTypeId(typeId) || isBuiltinTypeId(typeId)) return true;
    uint32_t idx = typeId - FIRST_CUSTOM_TYPE;
    if (idx >= customTypes_.size()) return false;
    if (customTypes_[idx] != nullptr) return true;
    // Not created yet -- check if it's a pointer whose base exists
    if (idx < shape_.typeEntries.size() &&
        static_cast<TypeEntryKind>(shape_.typeEntries[idx].entry.kind) == TEK_POINTER) {
        uint32_t baseId = shape_.typeEntries[idx].entry.baseTypeId;
        if (isBuiltinTypeId(baseId) || isNamedTypeId(baseId)) return true;
        uint32_t baseIdx = baseId - FIRST_CUSTOM_TYPE;
        return baseIdx < customTypes_.size() && customTypes_[baseIdx] != nullptr;
    }
    return false;
}

// isFullyResolved: does the type exist AND have its correct size?
// Forward-registered structs (size 0, no fields) are NOT fully resolved.
// Used for structs (field sizes) and enums (payload sizes).
bool ModuleReader::isTypeIdFullyResolved(uint32_t typeId, const std::vector<bool>& finalized) const {
    if (isBuiltinTypeId(typeId) || isNamedTypeId(typeId)) return true;
    uint32_t idx = typeId - FIRST_CUSTOM_TYPE;
    return idx < finalized.size() && finalized[idx];
}

// Sized to the FULL array (interface + any already-loaded partition + this
// one) so re-running skips already-resolved types.
std::vector<bool> ModuleReader::initialFinalizedFlags() const {
    std::vector<bool> finalized(customTypes_.size(), false);
    // Mark reused structs (from std/dependencies) and any partition resolved
    // by a prior loadTypeSection call as already finalized.
    for (uint32_t i = 0; i < customTypes_.size(); i++) {
        if ((customTypes_[i] && customTypes_[i]->size > 0) || shape_.typeEntries[i].settled)
            finalized[i] = true;
    }
    return finalized;
}

bool ModuleReader::resolveStructEntry(uint32_t i, std::vector<bool>& finalized) {
    const auto& entry = shape_.typeEntries[i].entry;
    const auto& fieldEntries = shape_.typeEntries[i].fields;

    // Forward-registered in Pass 1.  Finalize when all field
    // types are fully resolved (have correct sizes).
    bool allReady = true;
    for (const auto& f : fieldEntries) {
        if (f.typeId != 0 && !isTypeIdFullyResolved(f.typeId, finalized)) {
            // Exception: pointer types only need to exist
            // (their size is always 8 regardless of pointee).
            if (canResolveTypeId(f.typeId)) {
                auto fieldType = resolveEntryTypeId(f.typeId);
                if (fieldType && fieldType->kind == TypeInfo::Kind::POINTER)
                    continue;
            }
            allReady = false;
            break;
        }
    }
    // An alias target only has to EXIST, not be sized: the alias
    // stores a pointer to the same TypeInfo that gets finalized
    // later, so requiring a size here would deadlock a pair of
    // structs whose aliases name each other.
    for (const auto& a : shape_.typeEntries[i].aliases) {
        if (a.typeId != 0 && !canResolveTypeId(a.typeId)) { allReady = false; break; }
    }
    // Same rule for the generic arguments: they only have to
    // EXIST. A self-referential specialization (omap's
    // OMapNode<$0,$1> holds a buffer of pointers back to itself)
    // would deadlock on a size requirement.
    for (const auto& g : shape_.typeEntries[i].genericArgs) {
        if (g.typeId != 0 && !canResolveTypeId(g.typeId)) { allReady = false; break; }
    }
    if (!allReady) return false; // defer

    TypeInfo::Fields fields;
    for (const auto& f : fieldEntries) {
        fields.push_back(getString(f.nameStringId),
                         resolveEntryTypeId(f.typeId),
                         static_cast<size_t>(f.offset));
    }
    types_.finalizeStruct(customTypes_[i], fields);

    // Restore the scoped `using` aliases. Assigned rather than
    // appended so a re-resolve (a later partition re-running
    // Pass 2) cannot accumulate duplicates.
    if (!shape_.typeEntries[i].aliases.empty()) {
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> aliases;
        for (const auto& a : shape_.typeEntries[i].aliases) {
            aliases.emplace_back(getString(a.nameStringId), resolveEntryTypeId(a.typeId));
        }
        const_cast<TypeInfo*>(customTypes_[i])->typeAliases = std::move(aliases);
    }

    // Restored HERE as well as in the common tail: this case sets
    // `finalized[i]` and breaks inside the switch, so it never
    // reaches that tail.
    restoreGenericArgs(i, customTypes_[i]);

    if (entry.flags != 0) {
        types_.addTypeFlags(customTypes_[i], entry.flags);
    }

    PMOD_LOG("    -> finalized struct: '" << customTypes_[i]->name.c_str()
             << "' flags=0x" << std::hex << customTypes_[i]->flags << std::dec);
    finalized[i] = true;
    return true;
}

TypeInfo::ConstPointer ModuleReader::resolveEnumEntry(uint32_t i) {
    const auto& entry = shape_.typeEntries[i].entry;
    const auto& fieldEntries = shape_.typeEntries[i].fields;
    TypeInfo::ConstPointer type = nullptr;

    TypeInfo::ConstPointer tagType = nullptr;
    switch (entry.tagSize) {
        case 0: tagType = nullptr; break;
        case 1: tagType = types_.builtins().t_u8; break;
        case 2: tagType = types_.builtins().t_u16; break;
        case 4: tagType = types_.builtins().t_u32; break;
        case 8: tagType = types_.builtins().t_u64; break;
        default: tagType = types_.builtins().t_u8; break;
    }

    ISymbol enumName = getString(entry.nameStringId);
    ISymbol sourceModule = getString(entry.sourceModuleStringId);

    // Forward-declare or reuse existing enum
    if (!customTypes_[i]) {
        auto existing = types_.get(enumName, sourceModule);
        if (existing && existing->isEnum()) {
            customTypes_[i] = existing;
        } else {
            customTypes_[i] = types_.registerEnum(enumName.c_str(),
                                                   tagType, {}, {}, sourceModule,
                                                   getString(entry.genericBaseStringId));
        }
    }

    // Try to resolve payload types
    bool allReady = true;
    for (const auto& f : fieldEntries) {
        if (f.typeId != 0 && !canResolveTypeId(f.typeId)) {
            PMOD_LOG("  enum '" << enumName.c_str() << "' payload '"
                     << getString(f.nameStringId).c_str()
                     << "' typeId=" << f.typeId << " cannot resolve");
            allReady = false;
            break;
        }
    }
    if (!allReady) {
        PMOD_LOG("  enum '" << enumName.c_str() << "' DEFERRED");
        return nullptr;
    }
    PMOD_LOG("  enum '" << enumName.c_str() << "' all payloads ready, finalizing");

    type = customTypes_[i];
    std::vector<ISymbol> variantNames;
    std::vector<TypeInfo::ConstPointer> payloadTypes;
    variantNames.reserve(fieldEntries.size());
    payloadTypes.reserve(fieldEntries.size());

    for (const auto& f : fieldEntries) {
        variantNames.push_back(getString(f.nameStringId));
        payloadTypes.push_back(f.typeId != 0 ? resolveEntryTypeId(f.typeId) : types_.builtins().t_void);
    }

    PMOD_LOG("  enum '" << enumName.c_str()
             << "' type=" << (void*)type
             << " customTypes_[" << i << "]=" << (void*)customTypes_[i]);
    if (!type) {
        throw std::runtime_error("enum '" + std::string(enumName.c_str()) +
            "' type is null after allReady check, customTypes_[" +
            std::to_string(i) + "]=" +
            (customTypes_[i] ? customTypes_[i]->name.c_str() : "NULL"));
    }
    if (type->fields.names.empty() && !variantNames.empty()) {
        types_.finalizeEnum(const_cast<TypeInfo*>(type), tagType,
                           variantNames, payloadTypes);
    }
    return type;
}

TypeInfo::ConstPointer ModuleReader::resolveBufferEntry(uint32_t i) {
    const auto& entry = shape_.typeEntries[i].entry;

    if (!canResolveTypeId(entry.baseTypeId)) return nullptr; // defer
    auto elem = resolveEntryTypeId(entry.baseTypeId);
    const auto& sizeExprBlob = shape_.typeEntries[i].bufferSizeExprBlob;
    if (!sizeExprBlob.empty()) {
        // An EXPRESSION length (`u8<sizeof<T>()>`). The expression has
        // to be restored, not just the size: `size` is 0 for such a
        // buffer by construction, and a consumer that rebuilds it as a
        // plain zero-length buffer has nothing left to fold (`memory.swap`'s
        // temp would get an 8-byte slot for a 16-byte value).
        //
        // Deserialized HERE rather than after the table settles because
        // the expression is part of the buffer's interning identity, so
        // it must be present when the type is created; attaching it
        // afterwards would intern under the wrong key.
        //
        // That ordering means a type the expression NAMES may not exist
        // yet, so a resolution miss defers this entry to a later round
        // instead of silently yielding a node with a null type (whose
        // fold would then fail, and the buffer would keep size 0).
        const int missesBefore = astCtx_.unresolvedTypeIds;
        size_t blobOffset = 0;
        auto sizeExpr = Node::deserialize(sizeExprBlob.data(), blobOffset,
                                          sizeExprBlob.size(), astCtx_);
        if (astCtx_.unresolvedTypeIds != missesBefore) {
            astCtx_.unresolvedTypeIds = missesBefore;
            PMOD_LOG("  buffer[" << i << "] size expression names an "
                     "unresolved type -- DEFERRED");
            return nullptr;  // defer; the loud check after the loop catches a
                             // permanent failure
        }
        return types_.registerBuffer(elem, std::move(sizeExpr));
    }
    if (entry.valueParamIndex >= 0) {
        // NTTP value-param buffer `T<N>` -- reconstruct as
        // such so valueParamBufferIndex() recognises it
        // (inference/substitution depend on it); a plain
        // registerBuffer would drop the value-param-ness.
        return types_.registerValueParamBuffer(
            elem, static_cast<size_t>(entry.valueParamIndex));
    }
    // The element may exist without its layout (its own entry comes later): its stored size
    // then gives the count. Read as 0, `T<2>` came back as `T<0>`.
    size_t elemSize = elem ? elem->size : 0;
    if (elemSize == 0 && entry.baseTypeId >= FIRST_CUSTOM_TYPE
        && entry.baseTypeId - FIRST_CUSTOM_TYPE < shape_.typeEntries.size())
        elemSize = shape_.typeEntries[entry.baseTypeId - FIRST_CUSTOM_TYPE].entry.size;
    return types_.registerBuffer(elem, elemSize > 0 ? entry.size / elemSize : 0);
}

bool ModuleReader::resolveTypeEntryRound(const std::vector<bool>* scope, std::vector<bool>& finalized,
                                         uint32_t& resolved) {
    for (uint32_t i = 0; i < customTypes_.size(); i++) {
        if (finalized[i] || !typeEntryInScope(scope, i)) continue;

        const auto& entry = shape_.typeEntries[i].entry;
        const auto& fieldEntries = shape_.typeEntries[i].fields;
        TypeInfo::ConstPointer type = nullptr;

        switch (static_cast<TypeEntryKind>(entry.kind)) {
            case TEK_STRUCT: {
                if (resolveStructEntry(i, finalized)) resolved++;
                break;
            }

            case TEK_ENUM: {
                type = resolveEnumEntry(i);
                break;
            }

            case TEK_POINTER: {
                if (!canResolveTypeId(entry.baseTypeId)) break; // defer
                auto pointee = resolveEntryTypeId(entry.baseTypeId);
                type = types_.registerPointer(pointee);
                break;
            }

            case TEK_RVALUEREF: {
                if (!canResolveTypeId(entry.baseTypeId)) break; // defer
                auto baseType = resolveEntryTypeId(entry.baseTypeId);
                type = types_.registerRvalueRef(baseType);
                break;
            }

            case TEK_BUFFER: {
                type = resolveBufferEntry(i);
                break;
            }

            case TEK_VALUE_PARAM: {
                // Also a leaf, and re-interning by index restores the
                // identity that deduction compares against.
                type = types_.registerValueParam(
                    static_cast<size_t>(entry.valueParamIndex));
                break;
            }

            case TEK_SCOPED_ALIAS: {
                if (!canResolveTypeId(entry.baseTypeId)) break; // defer
                type = types_.registerScopedTypeAlias(resolveEntryTypeId(entry.baseTypeId),
                                                      getString(entry.nameStringId));
                break;
            }

            case TEK_ALIAS_APPLY: {
                // The arguments are its identity (they spell its name), so all of them first.
                const auto& stored = shape_.typeEntries[i].genericArgs;
                bool ready = true;
                for (const auto& g : stored) ready = ready && g.typeId != 0 && canResolveTypeId(g.typeId);
                if (!ready) break; // defer
                std::vector<TypeInfo::ConstPointer> args;
                for (const auto& g : stored) args.push_back(resolveEntryTypeId(g.typeId));
                type = types_.registerAliasApply(getString(entry.genericBaseStringId),
                                                 getString(entry.sourceModuleStringId), args);
                break;
            }

            case TEK_VALUE_CONST: {
                // A leaf: no base type to resolve, so it can never defer.
                // The value round-trips in `size`, and re-interning by value
                // restores pointer identity -- two modules that both mention
                // `pool<int, 4>` get the same VALUE_CONST and therefore the
                // same specialization, which is the whole reason the value is
                // a type.
                type = types_.registerValueConst(entry.size);
                break;
            }

            case TEK_CONST: {
                if (!canResolveTypeId(entry.baseTypeId)) break; // defer
                auto inner = resolveEntryTypeId(entry.baseTypeId);
                type = types_.registerConst(inner);
                break;
            }

            case TEK_FUNCTION_PTR:
            case TEK_LAMBDA:
            case TEK_CLOSURE: {
                bool allResolvable = true;
                for (const auto& f : fieldEntries) {
                    if (!canResolveTypeId(f.typeId)) { allResolvable = false; break; }
                }
                if (!allResolvable) break; // defer
                TypeInfo::Signature sig;
                for (const auto& f : fieldEntries) {
                    sig.push_back(resolveEntryTypeId(f.typeId));
                }
                if (entry.kind == TEK_CLOSURE) {
                    type = types_.registerClosure(sig, getString(entry.sourceModuleStringId));
                } else {
                    type = entry.kind == TEK_LAMBDA ? types_.registerLambda(sig)
                                                    : types_.registerFunctionPointer(sig);
                }
                break;
            }

            case TEK_COROUTINE: {
                if (!canResolveTypeId(entry.baseTypeId)) break; // defer
                auto yieldType = resolveEntryTypeId(entry.baseTypeId);
                ISymbol coroSourceMod = getString(entry.sourceModuleStringId);
                type = types_.registerCoroutine(yieldType, nullptr, coroSourceMod);
                break;
            }

            case TEK_ACTOR: {
                // baseTypeId carries the actor's message type (set by the
                // module writer from actorType->base). May be 0 for actors
                // with no `receives` clause; defer if it references a type
                // not yet resolved this pass.
                if (entry.baseTypeId != 0 && !canResolveTypeId(entry.baseTypeId)) break;
                ISymbol actorSourceMod = getString(entry.sourceModuleStringId);
                auto messageType = entry.baseTypeId != 0
                    ? resolveEntryTypeId(entry.baseTypeId)
                    : nullptr;
                type = types_.registerActor(getString(entry.nameStringId), actorSourceMod, messageType);
                break;
            }

            default:
                error_ = "Unknown type entry kind: " + std::to_string(entry.kind);
                PMOD_LOG("ERROR: " << error_);
                return false;
        }

        if (type && entry.flags != 0) {
            types_.addTypeFlags(type, entry.flags);
        }

        // Every kind other than TEK_STRUCT, which restores its own above.
        // Generic ENUMs need this just as much as structs: `Result<E,T>`
        // substitutes from these arguments, so an imported one with an
        // empty list would not substitute at all.
        restoreGenericArgs(i, type);

        if (type) {
            PMOD_LOG("    -> created type: '" << type->name.c_str() << "' ptr=" << (const void*)type);
            customTypes_[i] = type;
            finalized[i] = true;
            resolved++;
        }
    }
    return true;
}

bool ModuleReader::loadTypes() {   // interface type partition (ids [0..NT))
    if (typesLoaded_) return true;
    if (!stringsLoaded_ && !loadStrings()) return false;
    PROFILE("ModuleReader::loadTypes");
    PMOD_LOG("--- loadTypes (interface) ---");
    if (!loadTypeSection(SECTION_INTERFACE_TYPES, /*required=*/true)) return false;
    typesLoaded_ = true;
    return true;
}

bool ModuleReader::loadInternalTypes() {   // internal type partition (ids [NT..MT)); loadIR
    if (internalTypesLoaded_) return true;
    if (!typesLoaded_ && !loadTypes()) return false;
    // Internal type names live in the internal string partition -- ensure it's in.
    if (!internalStringsLoaded_ && !loadInternalStrings()) return false;
    PROFILE("ModuleReader::loadInternalTypes");
    PMOD_LOG("--- loadInternalTypes ---");
    if (!loadTypeSection(SECTION_INTERNAL_TYPES, /*required=*/false)) return false;
    // The internal partition is never exported, so its types are private whatever the order
    // this and the interface resolve run in.
    markUnexportedTypesPrivate(static_cast<uint32_t>(typeDecodeBase_),
                               static_cast<uint32_t>(typeDecodeBase_) + typeDecodeCount_, nullptr);
    internalTypesLoaded_ = true;
    return true;
}

// This module's own named structs and enums among customTypes_[from, to) that `iface` does not
// export (null: none is) marked private in the registry, so an importer cannot name them.
// A specialization is skipped: written as `Box<int>` it resolves through its template, which
// carries its own privacy.
void ModuleReader::markUnexportedTypesPrivate(uint32_t from, uint32_t to, const ModuleInterface* iface) {
    auto exported = [iface](TypeInfo::ConstPointer t) {
        if (!iface) return false;
        for (auto s : iface->structs) if (s == t) return true;
        for (auto e : iface->enums) if (e == t) return true;
        return false;
    };
    for (uint32_t i = from; i < to && i < customTypes_.size(); i++) {
        TypeInfo::ConstPointer t = customTypes_[i];
        if (!t || t->module != moduleName_ || !t->genericBase.empty()) continue;
        if (t->kind != TypeInfo::Kind::STRUCT && t->kind != TypeInfo::Kind::ENUM) continue;
        if (!exported(t)) types_.markTypePrivate(t);
    }
}

// Read the SECTION_TEMPLATES blob and register each body in the
// process-global TemplateStore. Hashes are content-based so they match
// what IRGen baked into mov_ri immediates at the write side; the loader
// gets the body the IR is about to ask for.
bool ModuleReader::loadTemplates() {
    if (templatesLoaded_) return true;
    if (!typesLoaded_ && !loadTypes()) return false;
    PROFILE("ModuleReader::loadTemplates");
    if (!astLoaded_ && !loadAST()) return false;
    std::vector<std::unique_ptr<Node>> bodies;
    if (!decodeTemplates(bodies)) return false;
    for (const auto& body : bodies) TemplateStore::global().registerTemplate(*body);
    templatesLoaded_ = true;
    return true;
}

bool ModuleReader::decodeTemplates(std::vector<std::unique_ptr<Node>>& out) {
    if (!typesLoaded_ && !loadTypes()) return false;
    auto* section = findSection(SECTION_TEMPLATES);
    if (!section) return true;  // No templates = module has no quote bodies. OK.

    readPos_ = section->offset;
    uint32_t count = 0;
    if (!read(count)) return false;

    PMOD_LOG("--- decodeTemplates: " << count << " bodies ---");

    for (uint32_t i = 0; i < count; ++i) {
        uint32_t blobSize = 0;
        if (!read(blobSize)) return false;
        if (blobSize == 0) continue;
        if (readPos_ + blobSize > size_) {
            error_ = "Templates section: blob exceeds file size";
            return false;
        }
        size_t blobOffset = 0;
        const uint8_t* blobStart = base_ + readPos_;
        auto body = Node::deserialize(blobStart, blobOffset, blobSize, astCtx_);
        readPos_ += blobSize;
        if (body) out.push_back(std::move(body));
    }
    return true;
}

bool ModuleReader::readGenericTypeTemplates(uint32_t count, std::vector<ISymbol>& loadedTemplateNames) {
    for (uint32_t i = 0; i < count; i++) {
        GenericTemplateEntry entry;
        if (!read(entry)) return false;

        ISymbol name = getString(entry.nameStringId);
        loadedTemplateNames.push_back(name);

        // Read type param names
        std::vector<ISymbol> typeParams;
        if (!readTypeParams(entry.typeParamCount, typeParams)) return false;

        // Read and deserialize main AST blob
        if (readPos_ + entry.astBlobSize > size_) {
            error_ = "AST blob exceeds file size";
            return false;
        }
        size_t blobOffset = 0;
        const uint8_t* blobStart = base_ + readPos_;
        int64_t nodesBefore = Node::liveNodeCount();
        auto astNode = Node::deserialize(blobStart, blobOffset, entry.astBlobSize, astCtx_);
        useTallyRecord(astNode.get(), &types_, moduleName_, name, ImportedAstKind::TYPE_TEMPLATE,
                       Node::liveNodeCount() - nodesBefore);
        readPos_ += entry.astBlobSize;

        // Register the generic type template
        auto kind = static_cast<TypeInfo::Kind>(entry.kind);
        PMOD_LOG("  GenericTemplate[" << i << "]: '" << name.c_str()
                 << "' kind=" << (int)kind << " typeParams=" << typeParams.size());
        types_.registerGenericType(name, std::move(typeParams), std::move(astNode), kind, moduleName_);
        if (auto* tmpl = types_.findGenericTemplate(name, moduleName_))
            tmpl->privateToModule = (entry.flags & GTT_FLAG_EXPORTED) == 0;
    }
    return true;
}

void ModuleReader::linkGenericTemplates(const std::vector<ISymbol>& loadedTemplateNames) {
    // Link generic type templates to their parameterized TypeInfos (e.g., HMap -> HMap<K,V>).
    // The parameterized TypeInfo was loaded in loadTypes() as a regular struct/enum entry;
    // here we connect it to the GenericTypeTemplate so flag propagation works during specialization.
    for (auto& tmplName : loadedTemplateNames) {
        auto* tmpl = types_.findGenericTemplate(tmplName, moduleName_);
        if (!tmpl || tmpl->templateTypeInfo) continue;
        // Build expected parameterized name: "Array<$0>", "HMap<$0,$1>", etc.
        std::string expected(tmplName.c_str());
        expected += '<';
        for (size_t p = 0; p < tmpl->typeParams.size(); ++p) {
            if (p > 0) expected += ',';
            expected += '$';
            expected += std::to_string(p);
        }
        expected += '>';
        for (auto* ct : customTypes_) {
            if (!ct) continue;
            if (ct->name.c_str() == std::string_view(expected)) {
                tmpl->templateTypeInfo = ct;
                PMOD_LOG("  Linked template '" << tmplName.c_str() << "' -> '" << ct->name.c_str()
                         << "' flags=0x" << std::hex << ct->flags << std::dec
                         << " ITERABLE=" << (types_.isIterable(ct) ? "yes" : "no"));
                break;
            }
        }
    }

}

// Called once the registry owns `decl`: an AST dropped on the way (a duplicate, a
// template missing here) must not leave a deferred body keyed by a freed node.
void ModuleReader::deferImportedBody(Node* decl, const std::shared_ptr<FrozenImportContext>& bodyCtx,
                                     std::vector<uint8_t>& bodyBytes) {
    if (!decl || bodyBytes.empty()) return;
    types_.deferGenericBody(decl, bodyCtx, std::move(bodyBytes));
    static const bool eager = kGenericBodyEager.asBool();
    if (eager) types_.ensureGenericBody(decl);
}

bool ModuleReader::readGenericFunctionEntry(uint32_t i, std::vector<ISymbol>& loadedGenericFuncNames,
                                            std::vector<CallableInfo*>& loadedConcreteInlines) {
    GenericFunctionEntry entry;
    if (!read(entry)) return false;

    ISymbol name = getString(entry.nameStringId);
    ISymbol owner = entry.ownerStringId != 0 ? getString(entry.ownerStringId) : ISymbol();

    // Read type param names (only for standalone generic functions)
    std::vector<ISymbol> typeParams;
    if (!readTypeParams(entry.typeParamCount, typeParams)) return false;

    // Read and deserialize AST blob
    if (readPos_ + entry.astBlobSize > size_) {
        error_ = "Generic function AST blob exceeds file size";
        return false;
    }
    size_t blobOffset = 0;
    const uint8_t* blobStart = base_ + readPos_;
    int64_t nodesBefore = Node::liveNodeCount();
    auto astNode = Node::deserialize(blobStart, blobOffset, entry.astBlobSize, astCtx_);
    if (useTallyOn()) {
        bool generic = !typeParams.empty()
            || (astNode && !astNode->functionDecl->valueParams.empty());
        ImportedAstKind kind = entry.role == GFN_CONSTRUCTOR ? ImportedAstKind::CTOR
                             : entry.role == GFN_DESTRUCTOR ? ImportedAstKind::DTOR
                             : generic ? ImportedAstKind::GENERIC_FN
                             : ImportedAstKind::CONCRETE_INLINE;
        useTallyRecord(astNode.get(), &types_, moduleName_, !owner.empty() ? owner : name,
                       kind, Node::liveNodeCount() - nodesBefore);
    }
    readPos_ += entry.astBlobSize;

    // The body stays serialized. Its named type ids are resolved
    // NOW, against this registry as it stands at import -- exactly what an eager decode here
    // would have resolved them to. Read before the branches below, one of which `continue`s.
    if (readPos_ + entry.bodyBlobSize
            + static_cast<size_t>(entry.namedTypeIdCount) * sizeof(uint32_t) > size_) {
        error_ = "Generic function body exceeds file size";
        return false;
    }
    std::vector<uint8_t> bodyBytes(base_ + readPos_, base_ + readPos_ + entry.bodyBlobSize);
    readPos_ += entry.bodyBlobSize;
    std::vector<uint32_t> namedIds(entry.namedTypeIdCount);
    for (auto& id : namedIds) {
        if (!read(id)) return false;
    }
    std::shared_ptr<FrozenImportContext> bodyCtx;
    if (!bodyBytes.empty()) {
        bodyCtx = frozenImportContext();
        for (uint32_t id : namedIds) bodyCtx->named.emplace(id, resolveTypeId(id));
    }

    PMOD_LOG("  GenericFunction[" << i << "]: '" << name.c_str()
             << "' role=" << (int)entry.role
             << " owner='" << (!owner.empty() ? owner.c_str() : "") << "'");

    if (entry.role == GFN_CONSTRUCTOR) {
        deferImportedBody(types_.addGenericCtor(owner, moduleName_, std::move(astNode)), bodyCtx, bodyBytes);
    } else if (entry.role == GFN_DESTRUCTOR) {
        deferImportedBody(types_.addGenericDtor(owner, moduleName_, std::move(astNode)), bodyCtx, bodyBytes);
    } else if (!typeParams.empty()
               || (astNode && !astNode->functionDecl->valueParams.empty())) {
        registerStandaloneGeneric(entry, name, std::move(astNode), bodyCtx, bodyBytes,
                                  loadedGenericFuncNames);
    } else {
        registerConcreteInline(entry, name, std::move(astNode), bodyCtx, bodyBytes,
                               loadedGenericFuncNames, loadedConcreteInlines);
    }
    return true;
}

void ModuleReader::registerStandaloneGeneric(const GenericFunctionEntry& entry, ISymbol name,
                                             std::unique_ptr<Node> astNode,
                                             const std::shared_ptr<FrozenImportContext>& bodyCtx,
                                             std::vector<uint8_t>& bodyBytes,
                                             std::vector<ISymbol>& loadedGenericFuncNames) {
    // Standalone generic function.
    //
    // VALUE PARAMS COUNT, not `typeParams` alone: a generic's parameters are
    // type params AND value params. An NTTP-only template --
    // `function<size_t N> capacity_bits(const bitset<N>* b)` -- has ZERO type
    // params; imported via `registerFunction` it would be a CONCRETE callable
    // whose parameter merely happens to be `const bitset<$vp:0>*`, so
    // `findAllGenerics` (which filters on kind == GENERIC) would never offer it
    // as an inference candidate, while the overload printer still lists it.
    //
    // The entry carries no value-param count, but it does not need to: the
    // AST blob round-trips `functionDecl->valueParams`, so the deserialized
    // node is the authority and no module-format change is required.
    // Extract signature from the deserialized function type
    auto funcType = astNode->functionDecl->type;
    if (funcType) {
        TypeInfo::Signature sig;
        for (auto t : funcType->fields.types) {
            sig.push_back(t);
        }
        // Skip if already registered (loadAST may run multiple times
        // when loadInterface is called repeatedly for new flag bits).
        //
        // ONLY WHEN THE EXISTING ENTRY IS ITSELF A GENERIC, which is what
        // this guard means by "already registered". Without the kind check a
        // mangle collision with a NON-generic of the same name would skip the
        // template entirely: a module exporting both `empty(const bitset*)`
        // and `empty<N>(const bitset<N>*)` would import only the first, and
        // the template would never become an inference candidate.
        ISymbol mangled = CallableRegistry::mangleName(name, sig);
        PMOD_LOG("  generic template '" << name.c_str() << "' sig.size=" << sig.size()
                 << " funcType='" << funcType->name.c_str() << "'");
        const bool exported = (entry.flags & GFN_FLAG_EXPORTED) != 0;
        auto* existing = callables_.get(mangled, moduleName_);
        if (existing && existing->kind == CallableInfo::ImplKind::GENERIC) {
            existing->privateToModule = !exported;
            loadedGenericFuncNames.push_back(name);
            return;
        }
        Node* decl = astNode.get();
        CallableInfo* ci = callables_.registerGeneric(name, std::move(sig),
                                                      std::move(astNode), moduleName_);
        if (ci) ci->privateToModule = !exported;
        // registerGeneric returns an existing generic WITHOUT taking the AST.
        if (ci && ci->genericAst == decl) deferImportedBody(decl, bodyCtx, bodyBytes);
        loadedGenericFuncNames.push_back(name);
    }
}

void ModuleReader::registerConcreteInline(const GenericFunctionEntry& entry, ISymbol name,
                                          std::unique_ptr<Node> astNode,
                                          const std::shared_ptr<FrozenImportContext>& bodyCtx,
                                          std::vector<uint8_t>& bodyBytes,
                                          std::vector<ISymbol>& loadedGenericFuncNames,
                                          std::vector<CallableInfo*>& loadedConcreteInlines) {
    // CONCRETE inlinable (a GFN_FUNCTION with NO parameters of either kind
    // -- the branch above claims every template with type params OR value
    // params, so what reaches here is a concrete
    // #inline whose source AST was transported for consumer inlining).
    // Do NOT registerGeneric it: its 0-arg
    // mangle equals the concrete signature, so the consumer would bind
    // it directly as a CALL and never re-check/inline. Register as a
    // concrete function, mark inline, and park the AST off declAst for
    // TypeChecker::recheckConcreteInline (clone+strip+check* on demand).
    auto funcType = astNode->functionDecl->type;
    if (funcType) {
        TypeInfo::Signature sig;
        for (auto t : funcType->fields.types) sig.push_back(t);
        bool isOp = astNode->functionDecl->isOperator;
        ISymbol mangled = CallableRegistry::mangleName(name, sig);
        CallableInfo* ci = callables_.get(mangled, moduleName_);
        if (!ci) {
            // Register as operator or function. An operator MUST use
            // registerOperator so the consumer's operator resolution
            // finds it (registerFunction would make `b[2]` miss it).
            ci = isOp ? callables_.registerOperator(name, astNode->functionDecl->fixity,
                                                    std::move(sig), moduleName_, mangled)
                      : callables_.registerFunction(name, std::move(sig),
                                                    moduleName_, mangled);
        }
        // Transported to expand the owner's code; an importer names it only if exported.
        if (ci) ci->privateToModule = (entry.flags & GFN_FLAG_EXPORTED) == 0;
        // Attach the transported AST for consumer inlining
        // (available_externally): direct calls / operator uses
        // inline while any baked body still serves address-take. Attach
        // once; never clobber a real consumer-rechecked declAst. Works
        // whether the concrete CI is fresh here or an already-registered
        // baked import (registerFunction/Operator dedup by mangle).
        if (ci && !ci->pendingInlineAst && !ci->declAst) {
            // The owner's verdict, not a re-derivation: a hot-only body keeps its
            // out-of-line calls everywhere but the hot callsites IRGen prices.
            if (entry.flags & GFN_FLAG_HOT_ONLY) ci->inlineHotOnly = true;
            else ci->isInline = true;
            Node* parked = astNode.get();
            callables_.parkInlineBody(ci, std::move(astNode));
            deferImportedBody(parked, bodyCtx, bodyBytes);
            loadedConcreteInlines.push_back(ci);
            INLINE_DEBUG_PRINT("[transport] attach %s -> %s\n", mangled.c_str(),
                               ci->inlineHotOnly ? "hot-only" : "inline");
        } else {
            INLINE_DEBUG_PRINT("[transport] attach %s -> skip (%s)\n", mangled.c_str(),
                               !ci ? "no callable" : ci->declAst ? "has declAst"
                                                                  : "already pending");
        }
        loadedGenericFuncNames.push_back(name);
    }
}

bool ModuleReader::readGenericFunctions(uint32_t count, std::vector<ISymbol>& loadedGenericFuncNames,
                                        std::vector<CallableInfo*>& loadedConcreteInlines) {
    for (uint32_t i = 0; i < count; i++) {
        if (!readGenericFunctionEntry(i, loadedGenericFuncNames, loadedConcreteInlines)) return false;
    }
    return true;
}

void ModuleReader::attachDependencyGlobals(const std::vector<ISymbol>& loadedTemplateNames,
                                           const std::vector<ISymbol>& loadedGenericFuncNames,
                                           const std::vector<CallableInfo*>& loadedConcreteInlines) {
    // Read module-own globals from SECTION_TEMPLATE_GLOBALS. Attach to this
    // module's templates for body name resolution.
    // Absent for an interface-only pmod -> no globals.
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> depGlobals;
    forEachTemplateGlobal([&](const DependencyGlobalEntry& dg) {
        ISymbol gname = getString(dg.nameStringId);
        auto gtype = resolveTypeId(dg.typeId);
        if (gtype) depGlobals.push_back({gname, gtype});
    });

    // Attach dependency globals to each type template loaded from this module
    if (!depGlobals.empty()) {
        for (auto tname : loadedTemplateNames) {
            auto* tmpl = types_.findGenericTemplate(tname, moduleName_);
            if (tmpl) {
                tmpl->dependencyGlobals = depGlobals;
            }
        }
    }

    // Attach dependency globals to generic functions loaded from this module
    if (!depGlobals.empty()) {
        for (auto fname : loadedGenericFuncNames) {
            for (auto* ci : callables_.genericsOwnedBy(fname, moduleName_))
                ci->dependencyGlobals = depGlobals;
        }

        // Concrete inlinables need the same module globals available
        // to the consumer re-check — e.g. a bindgen_lex predicate that reads the
        // private const CHAR_FLAGS. Without this the recheck's checkBlock fails
        // with "Undefined variable 'CHAR_FLAGS'".
        for (CallableInfo* ci : loadedConcreteInlines) {
            if (ci->module == moduleName_) ci->dependencyGlobals = depGlobals;
        }
    }
}

bool ModuleReader::loadAST() {
    PROFILE("ModuleReader::loadAST");
    if (astLoaded_) return true;
    if (!typesLoaded_ && !loadTypes()) return false;

    auto* section = findSection(SECTION_AST);
    if (!section) {
        astLoaded_ = true;
        return true;  // No AST section = ok (no generics)
    }

    readPos_ = section->offset;
    AstSectionHeader header;
    if (!read(header)) return false;

    PMOD_LOG("--- loadAST: " << header.templateCount << " templates, "
             << header.functionCount << " functions ---");

    // Track template names loaded in this session for applying dependency globals later
    std::vector<ISymbol> loadedTemplateNames;
    std::vector<ISymbol> loadedGenericFuncNames;
    std::vector<CallableInfo*> loadedConcreteInlines;

    // Read generic type templates
    if (!readGenericTypeTemplates(header.templateCount, loadedTemplateNames)) return false;

    linkGenericTemplates(loadedTemplateNames);

    // Read generic function templates
    if (!readGenericFunctions(header.functionCount, loadedGenericFuncNames, loadedConcreteInlines)) return false;

    attachDependencyGlobals(loadedTemplateNames, loadedGenericFuncNames, loadedConcreteInlines);

    astLoaded_ = true;
    return true;
}

void ModuleReader::restoreGenericArgs(uint32_t entryIndex, TypeInfo::ConstPointer type) {
    if (!type) return;
    // genericBase needs no restoration here: it travels as a string in the entry and
    // is passed to registerStruct / registerEnum when the type is registered. The
    // ARGUMENTS are real TypeInfo pointers, so they wait for Pass 2.
    const auto& stored = shape_.typeEntries[entryIndex].genericArgs;
    if (stored.empty()) return;

    // All or nothing: a half-built argument list is worse than none, because
    // substitution would then specialize against the wrong arity and register a
    // phantom type. Leaving it empty just means substitution declines.
    std::vector<TypeInfo::ConstPointer> args;
    args.reserve(stored.size());
    for (const auto& g : stored) {
        auto a = g.typeId != 0 ? resolveEntryTypeId(g.typeId) : nullptr;
        if (!a) {
            PMOD_LOG("    genericArg typeId=" << g.typeId
                     << " did not resolve for '" << type->name.c_str() << "'");
            return;
        }
        args.push_back(a);
    }
    // Assigned, not appended: Pass 2 is re-runnable as later partitions append,
    // and appending would duplicate the list on a re-resolve.
    const_cast<TypeInfo*>(type)->genericTypeArgs = std::move(args);
}

TypeInfo::ConstPointer ModuleReader::resolveTypeId(uint32_t typeId) {
    if (typeDict_ && !isNamedTypeId(typeId) && typeId >= FIRST_CUSTOM_TYPE)
        return resolveSharedTypeId(typeId - FIRST_CUSTOM_TYPE);
    return resolveEntryTypeId(typeId);
}

// A MODULE_SHARED_TYPES custom id names an entry in the session's PayloadTypeDict. The
// consumer's cache answers it if this registry has resolved it before. Otherwise the entry,
// and every entry it reaches that the consumer has not resolved, is copied into this reader's
// table with its ids made table-local, and the pmod resolution runs over them unchanged: the
// dictionary only changes where a table's entries come from.
TypeInfo::ConstPointer ModuleReader::resolveSharedTypeId(uint32_t dictId) {
    if (auto it = dictToLocal_.find(dictId); it != dictToLocal_.end())
        return resolveEntryTypeId(FIRST_CUSTOM_TYPE + it->second);
    std::vector<TypeInfo::ConstPointer>& cache = ctx_.payloadTypes;
    const uint64_t generation = typeDict_->generation();
    if (ctx_.payloadTypesGeneration != generation) {
        cache.clear();
        ctx_.payloadTypesGeneration = generation;
    }
    if (dictId < cache.size() && cache[dictId]) return cache[dictId];
    // A length expression's types were copied with its entry (blobTypeIds), so a miss while
    // a table is resolving means the writer did not list one.
    if (resolvingShared_)
        throw std::runtime_error("ModuleReader: shared type " + std::to_string(dictId)
            + " was reached while resolving shared types but is not in the copied closure");

    static compile_timing::Probe probe("payload.consume(sharedTypes)");
    compile_timing::ProbeScope scope(probe);
    const size_t base = customTypes_.size();
    std::vector<uint32_t> pending;   // table indices whose entries still hold dictionary ids
    auto localFor = [&](uint32_t id) -> uint32_t {
        if (isNamedTypeId(id) || id < FIRST_CUSTOM_TYPE) return id;
        const uint32_t d = id - FIRST_CUSTOM_TYPE;
        if (auto it = dictToLocal_.find(d); it != dictToLocal_.end()) return FIRST_CUSTOM_TYPE + it->second;
        const uint32_t local = static_cast<uint32_t>(customTypes_.size());
        dictToLocal_.emplace(d, local);
        localToDict_.resize(local + 1);
        localToDict_[local] = d;
        TypeInfo::ConstPointer known = d < cache.size() ? cache[d] : nullptr;
        StoredTypeEntry stored;
        stored.entry = typeDict_->at(d).def.entry;   // the kind is all a settled entry needs
        stored.settled = known != nullptr;
        shape_.typeEntries.push_back(std::move(stored));
        customTypes_.push_back(known);
        if (!known) pending.push_back(local);
        return FIRST_CUSTOM_TYPE + local;
    };
    localFor(FIRST_CUSTOM_TYPE + dictId);
    for (size_t p = 0; p < pending.size(); ++p) {   // grows as localFor reaches new entries
        const uint32_t local = pending[p];
        const PayloadTypeDict::Entry& e = typeDict_->at(localToDict_[local]);
        StoredTypeEntry def = e.def;
        def.entry.flags = e.flags.load(std::memory_order_relaxed);
        def.entry.baseTypeId = localFor(def.entry.baseTypeId);
        for (auto& f : def.fields) f.typeId = localFor(f.typeId);
        for (auto& a : def.aliases) a.typeId = localFor(a.typeId);
        for (auto& g : def.genericArgs) g.typeId = localFor(g.typeId);
        for (uint32_t id : e.blobTypeIds) localFor(id);
        shape_.typeEntries[local] = std::move(def);
    }

    typeDecodeBase_ = base;
    typeDecodeCount_ = static_cast<uint32_t>(customTypes_.size() - base);
    resolvingShared_ = true;
    bool ok = false;
    try {
        ok = resolveTypeSection();
    } catch (...) {
        resolvingShared_ = false;
        throw;
    }
    resolvingShared_ = false;
    if (!ok) throw std::runtime_error("ModuleReader: resolving shared payload types: " + error_);

    static const bool trace = kSharedTypeTrace.asBool();
    for (uint32_t local = static_cast<uint32_t>(base); local < customTypes_.size(); ++local) {
        if (shape_.typeEntries[local].settled || !customTypes_[local]) continue;
        const uint32_t d = localToDict_[local];
        if (trace)
            std::fprintf(stderr, "[shared-type] ctx=%p type='%s'@'%s' entryFlags=0x%llx typeFlags=0x%llx\n",
                (void*)&ctx_, customTypes_[local]->name.c_str(), customTypes_[local]->module.c_str(),
                (unsigned long long)shape_.typeEntries[local].entry.flags,
                (unsigned long long)customTypes_[local]->flags);
        if (cache.size() <= d) cache.resize(d + 1, nullptr);
        cache[d] = customTypes_[local];
    }
    return customTypes_[dictToLocal_.at(dictId)];
}

TypeInfo::ConstPointer ModuleReader::resolveEntryTypeId(uint32_t typeId) {
    // A named type id is written only for a TYPE_PARAM ("$0", "T") -- ModuleWriter::addType;
    // a scoped alias is a TEK_SCOPED_ALIAS entry -- so the name is a type parameter's.
    if (isNamedTypeId(typeId)) return types_.registerTypeParam(getString(getNameStringId(typeId)));

    if (isBuiltinTypeId(typeId)) return resolveBuiltinTypeId(types_, typeId);

    // Custom type index
    uint32_t idx = typeId - FIRST_CUSTOM_TYPE;
    if (idx < customTypes_.size()) {
        if (customTypes_[idx]) return customTypes_[idx];
        if (typesOnDemand_ && !shape_.typeEntries[idx].settled
            && !(idx < resolving_.size() && resolving_[idx])) {
            resolveTypeClosure(idx);
            return customTypes_[idx];
        }

        // Not created yet -- if it's a pointer whose base exists, create it now.
        // This handles cases where a pointer entry appears before its pointee
        // in the type table (e.g., Tree* before Tree in a recursive enum).
        if (idx < shape_.typeEntries.size() &&
            static_cast<TypeEntryKind>(shape_.typeEntries[idx].entry.kind) == TEK_POINTER) {
            auto pointee = resolveEntryTypeId(shape_.typeEntries[idx].entry.baseTypeId);
            if (pointee) {
                customTypes_[idx] = types_.registerPointer(pointee);
                return customTypes_[idx];
            }
        }
    }
    return nullptr;
}

// A builtin type id's TypeInfo in `types`. Shared by the reader and by the frozen context a
// deferred generic body decodes with, so the two can never map an id differently.
TypeInfo::ConstPointer resolveBuiltinTypeId(TypeRegistry& types, uint32_t typeId) {
    {
        const auto& b = types.builtins();
        // Handle platform aliases FIRST - they may overlap with fixed-size types
        if (typeId == TYPE_INT)    return b.t_int;
        if (typeId == TYPE_SIZE_T) return b.t_size_t;
        if (typeId == TYPE_FLOAT)  return b.t_float;
        if (typeId == TYPE_DOUBLE) return b.t_double;

        switch (typeId) {
            case TYPE_VOID:   return b.t_void;
            // `null` and `auto` are keywords, never registered types (`auto` is the
            // parser's nullptr sentinel), so no writer emits these ids.
            case TYPE_NULL:
            case TYPE_AUTO:
                throw std::runtime_error("module type id " + std::to_string(typeId) +
                                         " (null/auto) names no type");
            // Faithful nullptr roundtrip — see module_format.h
            // TYPE_NULLPTR doc + transphorm/type_checker.cpp's astHash
            // contract.
            case TYPE_NULLPTR: return nullptr;
            case TYPE_CHAR_ALIAS: return b.t_char;
            case TYPE_I8:     return b.t_i8;
            case TYPE_I16:    return b.t_i16;
            case TYPE_I32:    return b.t_i32;
            case TYPE_I64:    return b.t_i64;
            case TYPE_U8:     return b.t_u8;
            case TYPE_U16:    return b.t_u16;
            case TYPE_U32:    return b.t_u32;
            case TYPE_U64:    return b.t_u64;

            // The C-type aliases, restored AS THEMSELVES. Resolving them to the
            // fixed-size sibling would round-trip the size correctly and the
            // name wrongly, which is exactly the defect these ids exist to fix.
            case TYPE_SHORT:     return b.t_short;
            case TYPE_LONG:      return b.t_long;
            case TYPE_LONGLONG:  return b.t_longlong;
            case TYPE_UCHAR:     return b.t_uchar;
            case TYPE_USHORT:    return b.t_ushort;
            case TYPE_UINT:      return b.t_uint;
            case TYPE_ULONG:     return b.t_ulong;
            case TYPE_ULONGLONG: return b.t_ulonglong;
            case TYPE_F32:    return b.t_f32;
            case TYPE_F64:    return b.t_f64;
            case TYPE_BOOL:   return b.t_bool;
            case TYPE_CHARPTR: return b.t_char_ptr;   // first-class char* (module_writer match)

            // Macro-kernel comptime handle — see module_writer.cpp's
            // getBuiltinTypeId match. Resolves to the registered primitive
            // so pmods that reference Syntax in a payload type (e.g.
            // LiteralResult::ok_syntax) load correctly.
            case TYPE_SYNTAX: return b.t_syntax;

            default:
                return nullptr;
        }
    }
}

std::shared_ptr<FrozenImportContext> ModuleReader::frozenImportContext() {
    if (frozenCtx_) return frozenCtx_;
    // The frozen table is indexed by the ids in the bytes; a shared-types image's ids index
    // the session dictionary, not this table. Payloads carry no deferred bodies.
    if (typeDict_)
        throw std::runtime_error("ModuleReader: a shared-types image has no frozen import context");
    // resolveTypeId creates a pointer entry on its first reference, so resolve every custom id
    // before copying the table: the copy must hold what a later eager decode would have made.
    for (uint32_t idx = 0; idx < customTypes_.size(); ++idx)
        if (!customTypes_[idx]) resolveEntryTypeId(FIRST_CUSTOM_TYPE + idx);
    frozenCtx_ = std::make_shared<FrozenImportContext>(types_);
    frozenCtx_->strings = strings_;
    frozenCtx_->symbolStrings = (header_.flags & MODULE_SYMBOL_STRINGS) != 0;
    frozenCtx_->customTypes = customTypes_;
    frozenCtx_->sourceId = astCtx_.sourceId;
    return frozenCtx_;
}

ISymbol FrozenImportContext::getString(uint32_t id) {
    if (symbolStrings) return ISymbol::fromIndex(id);
    if (id < strings.size()) return strings[id];
    throw std::runtime_error("FrozenImportContext: string id " + std::to_string(id)
        + " is outside the import's string table (" + std::to_string(strings.size()) + ")");
}

TypeInfo::ConstPointer FrozenImportContext::resolveTypeId(uint32_t id) {
    if (isNamedTypeId(id)) {
        auto it = named.find(id);
        if (it != named.end()) return it->second;
        throw std::runtime_error("FrozenImportContext: named type id " + std::to_string(id)
            + " was not resolved at import -- the writer did not list it with the body");
    }
    if (isBuiltinTypeId(id)) return resolveBuiltinTypeId(types, id);
    uint32_t idx = id - FIRST_CUSTOM_TYPE;
    if (idx < customTypes.size()) return customTypes[idx];
    throw std::runtime_error("FrozenImportContext: custom type id " + std::to_string(id)
        + " is outside the import's type table (" + std::to_string(customTypes.size()) + ")");
}

bool ModuleReader::readTypeParams(uint8_t count, std::vector<ISymbol>& out) {
    for (uint8_t p = 0; p < count; p++) {
        uint32_t paramNameId;
        if (!read(paramNameId)) return false;
        out.push_back(getString(paramNameId));
    }
    // Ensure positional TYPE_PARAM placeholders exist so AST deserialization can resolve them
    for (size_t p = 0; p < out.size(); p++) types_.getTypeParam(p);
    return true;
}

ModuleInterface::GlobalDef ModuleReader::globalDefOf(const GlobalEntry& entry) {
    ModuleInterface::GlobalDef def;
    def.name = getString(entry.nameStringId);
    def.type = resolveTypeId(entry.typeId);
    def.isConst = entry.isConst != 0;
    def.externInitName = entry.externInitNameStringId != 0
        ? getString(entry.externInitNameStringId) : ISymbol();
    def.hasConstValue = entry.hasConstValue != 0;
    def.constValue = entry.constValue;
    return def;
}

ISymbol ModuleReader::getString(uint32_t stringId) {
    if (header_.flags & MODULE_SYMBOL_STRINGS) return ISymbol::fromIndex(stringId);
    if (stringId < strings_.size()) {
        return strings_[stringId];
    }
    return ISymbol();
}

bool ModuleReader::loadDependencies(ModuleInterface& iface) {
    PROFILE("ModuleReader::loadDependencies");
    auto* sec = findSection(SECTION_DEPENDENCIES);
    if (!sec) return true;  // No dependencies is valid

    readPos_ = sec->offset;

    DependencyTableHeader depHeader;
    if (!read(depHeader)) return false;

    PMOD_LOG("  dependencies count=" << depHeader.count);

    iface.dependencies.reserve(depHeader.count);
    for (uint32_t i = 0; i < depHeader.count; i++) {
        DependencyEntry entry;
        if (!read(entry)) return false;
        ModuleInterface::DependencyInfo dep;
        dep.name = getString(entry.moduleNameStringId);
        dep.hash = entry.expectedHash;
        iface.dependencies.push_back(dep);
        PMOD_LOG("    Dependency[" << i << "]: '" << dep.name.c_str() << "'");
    }

    return true;
}

std::unique_ptr<ModuleInterface> ModuleReader::loadInterface() {
    PROFILE("ModuleReader::loadInterface");
    PMOD_LOG("--- loadInterface ---");

    if (!headerLoaded_) {
        error_ = "File not opened";
        PMOD_LOG("ERROR: " << error_);
        return nullptr;
    }

    if (!loadTypes()) {
        return nullptr;
    }
    // SECTION_INTERFACE also carries INTERNAL function/global metadata (their
    // names + signatures, registered when a served body is consumed so its CALLs to
    // cross-module specializations resolve). Those names/types live in the internal partitions,
    // so append them here -- else the internal-fn names resolve to the empty
    // string and their eager registration is broken. No-op for an interface-only
    // pmod (the internal sections are simply absent).
    if (!loadInternalStrings()) return nullptr;
    if (!loadInternalTypes())   return nullptr;

    if (!loadAST()) {
        return nullptr;
    }

    // Register macro-kernel quote bodies in the process-global
    // TemplateStore so IR mov_ri-baked hashes resolve at __syn_instantiate
    // time. Idempotent: same-content bodies hash the same and the second
    // registration is a no-op.
    if (!loadTemplates()) {
        return nullptr;
    }

    PROFILE("ModuleReader::loadInterface::body");
    // Parse: decode the interface-body descriptors into shape_ (registry-free).
    if (!decodeInterfaceBody()) return nullptr;

    auto iface = std::make_unique<ModuleInterface>();
    iface->name = moduleName_;
    iface->sourceHash = sourceHash_;

    // Resolve: turn the decoded shape into this consumer's typed ModuleInterface.
    if (!resolveInterfaceBody(*iface)) return nullptr;

    // Load dependencies
    if (!loadDependencies(*iface)) {
        return nullptr;
    }

    if (const SectionEntry* lib = findSection(SECTION_STATIC_LIBRARY)) {
        if (lib->offset + size_t(lib->size) > size_) {
            error_ = "Static-library section is past the end of the module";
            return nullptr;
        }
        AotLibraryManifest manifest;
        if (!readAotLibraryManifest(base_ + lib->offset, lib->size, manifest, error_)) return nullptr;
        iface->staticLibrary = std::move(manifest);
    }

    // Internal (non-exported) globals + functions from SECTION_INTERNAL_META.
    // Absent for an interface-only publish (front-end, no IR) -- leaves the
    // internal lists empty, which is correct: a dependent's front-end doesn't
    // call the dep's internals; it picks them up later from the full pmod.
    if (!loadInternalMeta(*iface)) return nullptr;

    PMOD_LOG("Interface loaded successfully");
    return iface;
}

// Decode the SECTION_INTERFACE body (functions/structs/.../genericAliases) into shape_ -- pure byte
// decode, NO registry access (no resolveTypeId / no struct registration), so the result is a
// consumer-independent parsed form. resolveInterfaceBody turns it into a per-consumer ModuleInterface.
bool ModuleReader::decodeInterfaceBody() {
    auto* sec = findSection(SECTION_INTERFACE);
    if (!sec) {
        error_ = "Missing interface section";
        PMOD_LOG("ERROR: " << error_);
        return false;
    }

    if (!sectionInBounds(sec, "Interface section")) return false;

    readPos_ = sec->offset;

    if (!read(shape_.ifaceHeader)) return false;
    const InterfaceHeader& hdr = shape_.ifaceHeader;

    PMOD_LOG("  functions=" << hdr.functionCount
             << " structs=" << hdr.structCount
             << " enums=" << hdr.enumCount
             << " actors=" << hdr.actorCount
             << " globals=" << hdr.globalCount
             << " externs=" << hdr.externCount);

    // Functions (fixed head + paramCount ParamEntry tail)
    shape_.functions.resize(hdr.functionCount);
    for (uint32_t i = 0; i < hdr.functionCount; i++) {
        auto& sf = shape_.functions[i];
        if (!read(sf.entry)) return false;
        sf.params.resize(sf.entry.paramCount);
        for (uint16_t p = 0; p < sf.entry.paramCount; p++) {
            if (!read(sf.params[p])) return false;
        }
    }

    // Structs
    shape_.structs.resize(hdr.structCount);
    for (uint32_t i = 0; i < hdr.structCount; i++) {
        if (!read(shape_.structs[i])) return false;
    }

    // Enums
    shape_.enums.resize(hdr.enumCount);
    for (uint32_t i = 0; i < hdr.enumCount; i++) {
        if (!read(shape_.enums[i])) return false;
    }

    // Actors (fixed head + paramCount ParamEntry tail)
    shape_.actors.resize(hdr.actorCount);
    for (uint32_t i = 0; i < hdr.actorCount; i++) {
        auto& sa = shape_.actors[i];
        if (!read(sa.entry)) return false;
        sa.params.resize(sa.entry.paramCount);
        for (uint16_t p = 0; p < sa.entry.paramCount; p++) {
            if (!read(sa.params[p])) return false;
        }
    }

    // Globals (includes constants). The inline init AST blob is consumed later by
    // loadGlobalData from its own re-read of the section, so skip it here.
    shape_.globals.resize(hdr.globalCount);
    for (uint32_t i = 0; i < hdr.globalCount; i++) {
        if (!read(shape_.globals[i])) return false;
        if (shape_.globals[i].initAstBlobSize > 0) {
            readPos_ += shape_.globals[i].initAstBlobSize;
        }
    }

    // Extern function declarations (grouped by DLL: head + functionCount records,
    // each a fixed head + paramCount uint32 typeIds)
    shape_.externDlls.resize(hdr.externCount);
    for (uint32_t d = 0; d < hdr.externCount; d++) {
        auto& sd = shape_.externDlls[d];
        if (!read(sd.entry)) return false;
        sd.functions.resize(sd.entry.functionCount);
        for (uint32_t f = 0; f < sd.entry.functionCount; f++) {
            auto& sfn = sd.functions[f];
            if (!read(sfn.entry)) return false;
            sfn.paramTypeIds.resize(sfn.entry.paramCount);
            for (uint16_t p = 0; p < sfn.entry.paramCount; p++) {
                if (!read(sfn.paramTypeIds[p])) return false;
            }
        }
    }

    // Operator syntax registrations (#operator directives)
    shape_.operatorSyntax.resize(hdr.operatorSyntaxCount);
    for (uint32_t i = 0; i < hdr.operatorSyntaxCount; i++) {
        if (!read(shape_.operatorSyntax[i])) return false;
    }

    // Sigil literal registrations (#literal directives)
    shape_.literalSigils.resize(hdr.literalSigilCount);
    for (uint32_t i = 0; i < hdr.literalSigilCount; i++) {
        if (!read(shape_.literalSigils[i])) return false;
    }

    // #typesuffix registrations
    shape_.typeSuffixes.resize(hdr.typeSuffixCount);
    for (uint32_t i = 0; i < hdr.typeSuffixCount; i++) {
        if (!read(shape_.typeSuffixes[i])) return false;
    }

    // #on_register hooks
    shape_.registryHooks.resize(hdr.registryHookCount);
    for (auto& hook : shape_.registryHooks) {
        if (!read(hook.entry) || !readSignaturePattern(hook.pattern)) return false;
    }

    // `#trait ... requires` declarations
    shape_.traitRequirements.resize(hdr.traitRequirementsCount);
    for (auto& declared : shape_.traitRequirements) {
        if (!read(declared.entry)) return false;
        declared.functions.resize(declared.entry.functionCount);
        for (auto& f : declared.functions)
            if (!readSignaturePattern(f)) return false;
    }

    // Trait registrations (#trait directives)
    shape_.traits.resize(hdr.traitCount);
    for (uint32_t i = 0; i < hdr.traitCount; i++) {
        if (!read(shape_.traits[i])) return false;
    }

    // Trait-to-type associations (#addTrait directives)
    shape_.traitAssocs.resize(hdr.traitAssocCount);
    for (uint32_t i = 0; i < hdr.traitAssocCount; i++) {
        if (!read(shape_.traitAssocs[i])) return false;
    }

    // Generic type aliases (variable head: ids + two counts, then id runs)
    shape_.genericAliases.resize(hdr.genericAliasCount);
    for (uint32_t i = 0; i < hdr.genericAliasCount; i++) {
        auto& ga = shape_.genericAliases[i];
        uint16_t typeParamCount, specCount;
        if (!read(ga.nameId) || !read(ga.targetTypeId) || !read(typeParamCount) || !read(specCount))
            return false;

        ga.typeParamIds.resize(typeParamCount);
        for (uint16_t p = 0; p < typeParamCount; p++) {
            if (!read(ga.typeParamIds[p])) return false;
        }

        ga.specializations.resize(specCount);
        for (auto& spec : ga.specializations) {
            if (!read(spec.paramCount) || !read(spec.targetTypeId)) return false;
            spec.patternTypeIds.resize(typeParamCount);
            for (uint32_t& p : spec.patternTypeIds)
                if (!read(p)) return false;
        }
    }

    // Merge the backend facts (SECTION_FUNCTION_FACTS) back into each exported function's
    // flags, so every consumer of FunctionSig::flags sees them exactly as when they lived
    // in the FunctionEntry. Absent for a front-end publish: no facts yet.
    if (const SectionEntry* facts = findSection(SECTION_FUNCTION_FACTS)) {
        if (facts->offset + facts->size > size_ || facts->size < sizeof(uint32_t)) {
            error_ = "Function facts section is malformed";
            return false;
        }
        uint32_t count = 0;
        std::memcpy(&count, base_ + facts->offset, sizeof(count));
        if (sizeof(uint32_t) + size_t(count) * sizeof(FunctionFactsEntry) > facts->size) {
            error_ = "Function facts section is shorter than its count";
            return false;
        }
        FlatMap<uint32_t, uint16_t> factsByName;
        for (uint32_t i = 0; i < count; i++) {
            FunctionFactsEntry e;
            std::memcpy(&e, base_ + facts->offset + sizeof(uint32_t) + i * sizeof(FunctionFactsEntry), sizeof(e));
            factsByName[e.mangledNameStringId] = e.flags & FN_FACT_BITS;
        }
        for (auto& sf : shape_.functions) {
            auto it = factsByName.find(sf.entry.mangledNameStringId);
            if (it != factsByName.end()) sf.entry.flags |= it->second;
        }
    }

    // The exported and the internal functions' borrow facts, read into functionSigOf. Both
    // key by mangled-name string id, which is one id space across the two partitions.
    shape_.borrowFacts.clear();
    if (!readBorrowFacts(SECTION_BORROW_FACTS)) return false;
    if (!readBorrowFacts(SECTION_INTERNAL_BORROW_FACTS)) return false;
    if (!readStackFacts()) return false;

    return true;
}

bool ModuleReader::readSignaturePattern(ModuleShape::StoredSignaturePattern& stored) {
    if (!read(stored.entry)) return false;
    stored.signatureTypeIds.resize(stored.entry.signatureCount);
    for (uint32_t& typeId : stored.signatureTypeIds)
        if (!read(typeId)) return false;
    return true;
}

SignaturePattern ModuleReader::signaturePatternOf(const ModuleShape::StoredSignaturePattern& stored) {
    SignaturePattern pattern;
    pattern.name = getString(stored.entry.nameStringId);
    pattern.isOperator = stored.entry.isOperator != 0;
    pattern.fixity = static_cast<Fixity>(stored.entry.fixity);
    for (size_t p = 0; p < stored.entry.typeParamCount; ++p) pattern.typeParams.push_back(types_.getTypeParam(p));
    for (uint32_t typeId : stored.signatureTypeIds) pattern.signature.push_back(resolveTypeId(typeId));
    return pattern;
}

// SECTION_STACK_FACTS into shape_.stackFacts. An absent section is no summaries, not an error.
bool ModuleReader::readStackFacts() {
    shape_.stackFacts.clear();
    const SectionEntry* sec = findSection(SECTION_STACK_FACTS);
    if (!sec) return true;
    if (sec->offset + sec->size > size_ || sec->size < sizeof(uint32_t)) {
        error_ = "Stack facts section is malformed";
        return false;
    }
    uint32_t count = 0;
    std::memcpy(&count, base_ + sec->offset, sizeof(count));
    if (sizeof(uint32_t) + size_t(count) * sizeof(StackFactsEntry) > sec->size) {
        error_ = "Stack facts section is shorter than its count";
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        StackFactsEntry e;
        std::memcpy(&e, base_ + sec->offset + sizeof(uint32_t) + i * sizeof(StackFactsEntry), sizeof(e));
        StackSummary s;
        s.known = true;
        s.unbounded = e.unbounded != 0;
        s.bytes = e.bytes;
        shape_.stackFacts[e.mangledNameStringId] = s;
    }
    return true;
}

// One SECTION_BORROW_FACTS-format section into shape_.borrowFacts (module_format.h). An absent
// section is no facts, not an error.
bool ModuleReader::readBorrowFacts(SectionType type) {
    const SectionEntry* sec = findSection(type);
    if (!sec) return true;
    if (sec->offset + sec->size > size_) {
        error_ = "Borrow facts section is malformed";
        return false;
    }
    const uint8_t* p = base_ + sec->offset;
    const uint8_t* end = p + sec->size;
    auto take = [&](void* out, size_t n) {
        if (size_t(end - p) < n) return false;
        std::memcpy(out, p, n);
        p += n;
        return true;
    };
    uint32_t count = 0;
    if (!take(&count, sizeof(count))) { error_ = "Borrow facts section is malformed"; return false; }
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t nameId = 0;
        uint16_t results = 0, stores = 0, frees = 0;
        if (!take(&nameId, sizeof(nameId)) || !take(&results, sizeof(results)) ||
            !take(&stores, sizeof(stores)) || !take(&frees, sizeof(frees))) {
            error_ = "Borrow facts section is shorter than its count";
            return false;
        }
        // A result or a free: a reference and its part's string id (0: the whole).
        auto partRef = [&](BorrowPartRef* out) {
            uint16_t v = 0;
            uint32_t partId = 0;
            if (!take(&v, sizeof(v)) || !take(&partId, sizeof(partId))) {
                error_ = "Borrow facts entry is truncated";
                return false;
            }
            out->ref = decodeBorrowRef(v);
            if (partId != 0) {
                // An internal function's part may be in the internal string partition, which is
                // otherwise loaded with the IR; only a part named there pays for it here. A
                // MODULE_SYMBOL_STRINGS image (a spec-store payload) has no table: the id is the
                // ISymbol's own index.
                const bool table = (header_.flags & MODULE_SYMBOL_STRINGS) == 0;
                if (table && partId >= strings_.size() && !loadInternalStrings()) return false;
                if (table && partId >= strings_.size()) {
                    error_ = "Borrow facts part is not a string";
                    return false;
                }
                out->part = getString(partId);
            }
            return true;
        };
        BorrowFacts f;
        f.known = true;
        for (uint16_t r = 0; r < results; ++r) {
            BorrowPartRef res;
            if (!partRef(&res)) return false;
            f.result.push_back(res);
        }
        for (uint16_t s = 0; s < stores; ++s) {
            uint16_t into = 0, from = 0;
            if (!take(&into, sizeof(into)) || !take(&from, sizeof(from))) {
                error_ = "Borrow facts entry is truncated";
                return false;
            }
            f.stores.push_back({decodeBorrowRef(into), decodeBorrowRef(from)});
        }
        for (uint16_t k = 0; k < frees; ++k) {
            BorrowPartRef fr;
            if (!partRef(&fr)) return false;
            f.frees.push_back(fr);
        }
        shape_.borrowFacts[nameId] = std::move(f);
    }
    return true;
}

ModuleInterface::FunctionSig ModuleReader::functionSigOf(const FunctionEntry& entry) {
    ModuleInterface::FunctionSig sig;
    sig.name = getString(entry.nameStringId);
    sig.mangledName = getString(entry.mangledNameStringId);
    sig.returnType = resolveTypeId(entry.returnTypeId);
    sig.flags = entry.flags;
    if (entry.sourceModuleStringId != 0) {
        sig.sourceModule = getString(entry.sourceModuleStringId);
    }
    auto borrow = shape_.borrowFacts.find(entry.mangledNameStringId);
    if (borrow != shape_.borrowFacts.end()) sig.borrow = borrow->second;
    auto stack = shape_.stackFacts.find(entry.mangledNameStringId);
    if (stack != shape_.stackFacts.end()) sig.stack = stack->second;
    return sig;
}

// Resolve the decoded shape_ into a per-consumer ModuleInterface: string-ids -> ISymbol (global),
// type-ids -> TypeInfo* in this consumer's registry (resolveTypeId). No byte reads happen here.
bool ModuleReader::resolveInterfaceBody(ModuleInterface& iface) {
    // Functions
    PROFILE("Reader::iface::functions");
    iface.functions.reserve(shape_.functions.size());
    for (uint32_t i = 0; i < shape_.functions.size(); i++) {
        const FunctionEntry& entry = shape_.functions[i].entry;
        ModuleInterface::FunctionSig sig = functionSigOf(entry);

        PMOD_LOG("  Function[" << i << "]: '" << sig.name.c_str()
                 << "' mangled='" << sig.mangledName.c_str()
                 << "' params=" << entry.paramCount
                 << " flags=0x" << std::hex << sig.flags << std::dec
                 << " sourceModule='" << (sig.sourceModule.empty() ? "(this)" : sig.sourceModule.c_str()) << "'");

        sig.params.reserve(shape_.functions[i].params.size());
        for (const auto& param : shape_.functions[i].params) {
            sig.params.push_back({getString(param.nameStringId), resolveTypeId(param.typeId)});
        }

        // Add void sentinel for no-param functions so signature always has
        // [returnType, firstParam] format matching CallableRegistry conventions
        if (sig.params.empty()) {
            sig.params.push_back({ISymbol(), types_.builtins().t_void});
        }

        iface.functions.push_back(std::move(sig));
    }

    // Structs
    iface.structs.reserve(shape_.structs.size());
    for (const auto& entry : shape_.structs) {
        iface.structs.push_back(resolveTypeId(entry.typeId));
    }

    // Enums
    iface.enums.reserve(shape_.enums.size());
    for (const auto& entry : shape_.enums) {
        iface.enums.push_back(resolveTypeId(entry.typeId));
    }
    markUnexportedTypesPrivate(0, static_cast<uint32_t>(customTypes_.size()), &iface);

    // Actors
    iface.actors.reserve(shape_.actors.size());
    for (const auto& sa : shape_.actors) {
        ModuleInterface::ActorSig sig;
        sig.name = getString(sa.entry.nameStringId);
        sig.flags = sa.entry.flags;

        sig.params.reserve(sa.params.size());
        for (const auto& param : sa.params) {
            sig.params.push_back({getString(param.nameStringId), resolveTypeId(param.typeId)});
        }

        iface.actors.push_back(std::move(sig));
    }

    // Globals (includes constants)
    iface.globals.reserve(shape_.globals.size());
    for (uint32_t i = 0; i < shape_.globals.size(); i++) {
        const GlobalEntry& entry = shape_.globals[i];

        ModuleInterface::GlobalDef def = globalDefOf(entry);

        PMOD_LOG("  Global[" << i << "]: '" << def.name.c_str()
                 << "' isConst=" << def.isConst
                 << " offset=" << entry.offset
                 << " size=" << entry.size
                 << " initAstBlobSize=" << entry.initAstBlobSize);

        iface.globals.push_back(std::move(def));
    }

    // Extern function declarations (grouped by DLL)
    iface.externDlls.reserve(shape_.externDlls.size());
    for (uint32_t d = 0; d < shape_.externDlls.size(); d++) {
        const auto& sd = shape_.externDlls[d];

        ModuleInterface::ExternDllDef dllDef;
        dllDef.dllPath = getString(sd.entry.dllPathStringId);
        PMOD_LOG("  Extern DLL[" << d << "]: '" << dllDef.dllPath.c_str()
                 << "' functions=" << sd.entry.functionCount);

        dllDef.functions.reserve(sd.functions.size());
        for (uint32_t f = 0; f < sd.functions.size(); f++) {
            const auto& sfn = sd.functions[f];

            ModuleInterface::ExternFunctionDef fnDef;
            fnDef.alias = getString(sfn.entry.aliasStringId);
            fnDef.symbol = getString(sfn.entry.symbolStringId);
            fnDef.returnType = resolveTypeId(sfn.entry.returnTypeId);

            fnDef.isVariadic = sfn.entry.isVariadic != 0;
            fnDef.exported = (sfn.entry.flags & EXTERN_FLAG_EXPORTED) != 0;
            fnDef.declared = (sfn.entry.flags & EXTERN_FLAG_DECLARED) != 0;
            fnDef.paramTypes.reserve(sfn.paramTypeIds.size());
            for (uint32_t paramTypeId : sfn.paramTypeIds) {
                fnDef.paramTypes.push_back(resolveTypeId(paramTypeId));
            }

            PMOD_LOG("    Extern[" << f << "]: alias='" << fnDef.alias.c_str()
                     << "' symbol='" << fnDef.symbol.c_str() << "'");

            dllDef.functions.push_back(std::move(fnDef));
        }

        iface.externDlls.push_back(std::move(dllDef));
    }

    // Operator syntax registrations (#operator directives)
    iface.operatorSyntax.reserve(shape_.operatorSyntax.size());
    for (uint32_t i = 0; i < shape_.operatorSyntax.size(); i++) {
        const OperatorSyntaxEntry& entry = shape_.operatorSyntax[i];

        ModuleInterface::OperatorSyntaxDef def;
        def.lexeme = getString(entry.lexemeStringId);
        def.fixity = static_cast<Fixity>(entry.fixity);
        def.precedence = entry.precedence;
        def.assoc = (entry.assoc == 1) ? Assoc::RIGHT : Assoc::LEFT;
        def.sourceModule = (entry.sourceModuleStringId == 0)
            ? ISymbol() : getString(entry.sourceModuleStringId);
        def.declSequenceIndex = entry.declSequenceIndex;

        PMOD_LOG("  OperatorSyntax[" << i << "]: '" << def.lexeme.c_str()
                 << "' fixity=" << static_cast<int>(def.fixity)
                 << " prec=" << def.precedence
                 << " src='" << (def.sourceModule.empty() ? "(script)" : def.sourceModule.c_str())
                 << "' idx=" << def.declSequenceIndex);

        iface.operatorSyntax.push_back(std::move(def));
    }

    // Sigil literal registrations (#literal directives)
    iface.literalSigils.reserve(shape_.literalSigils.size());
    for (uint32_t i = 0; i < shape_.literalSigils.size(); i++) {
        const LiteralSigilEntry& entry = shape_.literalSigils[i];

        ModuleInterface::LiteralSigilDef def;
        def.prefix = (entry.prefixStringId == 0) ? ISymbol() : getString(entry.prefixStringId);
        def.open = static_cast<char>(entry.openChar);
        def.close = static_cast<char>(entry.closeChar);
        def.handlerName = getString(entry.handlerNameStringId);
        def.sourceModule = (entry.sourceModuleStringId == 0)
            ? ISymbol() : getString(entry.sourceModuleStringId);
        def.declSequenceIndex = entry.declSequenceIndex;

        PMOD_LOG("  LiteralSigil[" << i << "]: prefix='"
                 << (def.prefix.empty() ? "(none)" : def.prefix.c_str())
                 << "' open=" << def.open << " close=" << def.close
                 << " handler='" << def.handlerName.c_str()
                 << "' src='" << (def.sourceModule.empty() ? "(script)" : def.sourceModule.c_str())
                 << "' idx=" << def.declSequenceIndex);

        iface.literalSigils.push_back(std::move(def));
    }

    // #typesuffix registrations
    iface.typeSuffixes.reserve(shape_.typeSuffixes.size());
    for (const auto& entry : shape_.typeSuffixes) {
        ModuleInterface::TypeSuffixDef def;
        def.binderName = getString(entry.binderStringId);
        def.suffixToken = getString(entry.suffixTokenStringId);
        def.rhsType = resolveTypeId(entry.rhsTypeId);
        def.sourceModule = (entry.sourceModuleStringId == 0)
            ? ISymbol() : getString(entry.sourceModuleStringId);
        iface.typeSuffixes.push_back(std::move(def));
    }

    // #on_register hooks
    iface.registryHooks.reserve(shape_.registryHooks.size());
    for (const auto& stored : shape_.registryHooks) {
        const RegistryHookEntry& entry = stored.entry;
        RegistryHook hook;
        hook.pattern = signaturePatternOf(stored.pattern);
        hook.handlerName = getString(entry.handlerNameStringId);
        hook.sourceModule = (entry.sourceModuleStringId == 0)
            ? ISymbol() : getString(entry.sourceModuleStringId);
        hook.declSequenceIndex = entry.declSequenceIndex;
        PMOD_LOG("  RegistryHook: '" << hook.pattern.name.c_str() << "' src='" << hook.sourceModule.c_str()
                 << "' idx=" << hook.declSequenceIndex);
        iface.registryHooks.push_back(std::move(hook));
    }

    // `#trait ... requires` declarations
    iface.traitRequirements.reserve(shape_.traitRequirements.size());
    for (const auto& stored : shape_.traitRequirements) {
        const TraitRequirementsEntry& entry = stored.entry;
        TraitRequirements declared;
        declared.trait = getString(entry.traitNameStringId);
        declared.sourceModule = (entry.sourceModuleStringId == 0)
            ? ISymbol() : getString(entry.sourceModuleStringId);
        declared.declSequenceIndex = entry.declSequenceIndex;
        for (const auto& f : stored.functions) declared.functions.push_back(signaturePatternOf(f));
        PMOD_LOG("  TraitRequirements: '" << declared.trait.c_str() << "' src='" << declared.sourceModule.c_str()
                 << "' idx=" << declared.declSequenceIndex << " functions=" << declared.functions.size());
        iface.traitRequirements.push_back(std::move(declared));
    }

    // Trait registrations (#trait directives)
    iface.traits.reserve(shape_.traits.size());
    for (uint32_t i = 0; i < shape_.traits.size(); i++) {
        ISymbol traitName = getString(shape_.traits[i].nameStringId);
        PMOD_LOG("  Trait[" << i << "]: '" << traitName.c_str() << "'");
        iface.traits.push_back(traitName);
    }

    // Trait-to-type associations (#addTrait directives)
    iface.traitAssocs.reserve(shape_.traitAssocs.size());
    for (uint32_t i = 0; i < shape_.traitAssocs.size(); i++) {
        ISymbol typeName = getString(shape_.traitAssocs[i].typeNameStringId);
        ISymbol typeModule = getString(shape_.traitAssocs[i].typeModuleStringId);
        ISymbol traitName = getString(shape_.traitAssocs[i].traitNameStringId);
        bool isGeneric = shape_.traitAssocs[i].isGeneric != 0;
        PMOD_LOG("  TraitAssoc[" << i << "]: type='" << typeName.c_str() << "' module='"
                 << typeModule.c_str() << "' trait='" << traitName.c_str() << "'"
                 << (isGeneric ? " (generic template)" : ""));
        iface.traitAssocs.push_back({typeName, typeModule, traitName, isGeneric});
    }

    // Generic type aliases
    for (uint32_t i = 0; i < shape_.genericAliases.size(); i++) {
        const auto& ga = shape_.genericAliases[i];

        GenericTypeAlias alias;
        alias.name = getString(ga.nameId);
        alias.target = resolveTypeId(ga.targetTypeId);   // TYPE_NULLPTR -> none

        for (uint32_t tpId : ga.typeParamIds) {
            alias.typeParams.push_back(getString(tpId));
        }

        for (const auto& stored : ga.specializations) {
            GenericTypeAliasSpecialization spec;
            spec.paramCount = stored.paramCount;
            spec.target = resolveTypeId(stored.targetTypeId);
            for (uint32_t p : stored.patternTypeIds) spec.pattern.push_back(resolveTypeId(p));
            alias.specializations.push_back(std::move(spec));
        }

        iface.genericTypeAliases.push_back(std::move(alias));
        PMOD_LOG("  GenericAlias[" << i << "]: '" << iface.genericTypeAliases.back().name.c_str() << "'");
    }

    return true;
}

// Seek SECTION_INTERNAL_META (a separate, order-independent section) and read
// the non-exported globals + functions into the interface. Missing section is
// success with empty lists (interface-only pmod).
bool ModuleReader::loadInternalMeta(ModuleInterface& iface) {
    const auto* sec = findSection(SECTION_INTERNAL_META);
    if (!sec) return true;  // interface-only publish: no internal metadata yet

    size_t savedPos = readPos_;
    readPos_ = sec->offset;

    InternalMetaHeader header;
    if (!read(header)) { readPos_ = savedPos; return false; }

    iface.internalGlobals.reserve(header.globalCount);
    for (uint32_t i = 0; i < header.globalCount; i++) {
        GlobalEntry entry;
        if (!read(entry)) { readPos_ = savedPos; return false; }

        ModuleInterface::GlobalDef def = globalDefOf(entry);
        iface.internalGlobals.push_back(std::move(def));

        // Skip init AST blob if present
        if (entry.initAstBlobSize > 0) readPos_ += entry.initAstBlobSize;
        PMOD_LOG("  InternalGlobal[" << i << "]: '" << def.name.c_str()
                 << "' offset=" << entry.offset << " size=" << entry.size);
    }

    iface.internalFunctions.reserve(header.functionCount);
    for (uint32_t i = 0; i < header.functionCount; i++) {
        FunctionEntry entry;
        if (!read(entry)) { readPos_ = savedPos; return false; }
        ModuleInterface::FunctionSig sig = functionSigOf(entry);

        for (uint16_t p = 0; p < entry.paramCount; p++) {
            ParamEntry pe;
            if (!read(pe)) { readPos_ = savedPos; return false; }
            sig.params.push_back({getString(pe.nameStringId), resolveTypeId(pe.typeId)});
        }
        iface.internalFunctions.push_back(std::move(sig));
        PMOD_LOG("  InternalFunction[" << i << "]: '" << sig.name.c_str()
                 << "' mangled='" << sig.mangledName.c_str()
                 << "' flags=0x" << std::hex << sig.flags << std::dec
                 << " sourceModule='" << (sig.sourceModule.empty() ? "(this)" : sig.sourceModule.c_str()) << "'");
    }

    readPos_ = savedPos;
    return true;
}

std::optional<uint16_t> ModuleReader::functionFlagsOf(ISymbol mangled) {
    indexFunctionFacts();
    auto it = flagsByMangled_.find(mangled);
    if (it == flagsByMangled_.end()) return std::nullopt;
    return it->second;
}

std::optional<ISymbol> ModuleReader::functionNameOf(ISymbol mangled) {
    indexFunctionFacts();
    auto it = nameByMangled_.find(mangled);
    if (it == nameByMangled_.end()) return std::nullopt;
    return it->second;
}

BorrowFacts ModuleReader::functionBorrowFactsOf(ISymbol mangled) {
    indexFunctionFacts();
    auto it = borrowByMangled_.find(mangled);
    return it == borrowByMangled_.end() ? BorrowFacts() : it->second;
}

StackSummary ModuleReader::functionStackSummaryOf(ISymbol mangled) {
    indexFunctionFacts();
    auto it = stackByMangled_.find(mangled);
    return it == stackByMangled_.end() ? StackSummary{} : it->second;
}

void ModuleReader::indexFunctionFacts() {
    if (!flagsIndexed_) {
        flagsIndexed_ = true;
        const size_t savedPos = readPos_;
        if (!loadInternalStrings() || !decodeInterfaceBody())
            throw std::runtime_error("functionFlagsOf: cannot decode " + std::string(moduleName_.c_str())
                + "'s interface: " + error_);
        for (const StoredFunctionEntry& sf : shape_.functions) {
            const ISymbol mangled = getString(sf.entry.mangledNameStringId);
            flagsByMangled_[mangled] = sf.entry.flags;
            nameByMangled_[mangled] = getString(sf.entry.nameStringId);
        }
        for (const auto& [nameId, facts] : shape_.borrowFacts)
            borrowByMangled_[getString(nameId)] = facts;
        for (const auto& [nameId, summary] : shape_.stackFacts)
            stackByMangled_[getString(nameId)] = summary;
        if (const SectionEntry* sec = findSection(SECTION_INTERNAL_META)) {
            readPos_ = sec->offset;
            InternalMetaHeader header;
            bool ok = read(header);
            for (uint32_t i = 0; ok && i < header.globalCount; i++) {
                GlobalEntry entry;
                ok = read(entry);
                if (ok) readPos_ += entry.initAstBlobSize;
            }
            for (uint32_t i = 0; ok && i < header.functionCount; i++) {
                FunctionEntry entry;
                ok = read(entry);
                if (!ok) break;
                const ISymbol mangled = getString(entry.mangledNameStringId);
                flagsByMangled_[mangled] = entry.flags;
                nameByMangled_[mangled] = getString(entry.nameStringId);
                readPos_ += size_t(entry.paramCount) * sizeof(ParamEntry);
            }
            if (!ok)
                throw std::runtime_error("functionFlagsOf: " + std::string(moduleName_.c_str())
                    + "'s internal metadata is truncated: " + error_);
        }
        readPos_ = savedPos;
    }
}

// SECTION_RODATA: RodataSectionHeader + entry table (offset/size) + raw bytes. Registry-free.
bool ModuleReader::readRodataSection(std::vector<std::pair<uint32_t, uint32_t>>& entries,
                                     std::vector<char>& bytes) {
    auto* rodataSec = findSection(SECTION_RODATA);
    if (!rodataSec || rodataSec->size == 0) return true;
    if (!sectionInBounds(rodataSec, "Rodata section")) return false;
    if (rodataSec->size < sizeof(RodataSectionHeader)) {
        error_ = "Rodata section too small for header";
        return false;
    }
    const uint8_t* p = reinterpret_cast<const uint8_t*>(base_) + rodataSec->offset;
    const uint8_t* end = p + rodataSec->size;
    RodataSectionHeader hdr;
    std::memcpy(&hdr, p, sizeof(hdr));
    p += sizeof(hdr);
    if (p + static_cast<size_t>(hdr.entryCount) * sizeof(RodataEntryRecord) + hdr.dataSize > end) {
        error_ = "Rodata section header sizes exceed section";
        return false;
    }
    entries.reserve(hdr.entryCount);
    for (uint32_t i = 0; i < hdr.entryCount; ++i) {
        RodataEntryRecord rec;
        std::memcpy(&rec, p, sizeof(rec));
        p += sizeof(rec);
        entries.emplace_back(rec.offset, rec.size);
    }
    bytes.resize(hdr.dataSize);
    std::memcpy(bytes.data(), p, hdr.dataSize);
    PMOD_LOG("  Loaded " << hdr.dataSize << " bytes of rodata, " << hdr.entryCount << " entries");
    return true;
}

bool ModuleReader::loadRodata(RodataSegment& out) {
    if (!headerLoaded_) { error_ = "File not opened"; return false; }
    std::vector<std::pair<uint32_t, uint32_t>> entries;
    std::vector<char> bytes;
    if (!readRodataSection(entries, bytes)) return false;
    out = RodataSegment::fromSerialized(std::move(bytes), entries);
    return true;
}

// The layout entries of loadGlobalData's result, by global name.
struct GlobalLayoutIndex {
    FlatMap<ISymbol, size_t> own{};   // into variables
    FlatMap<ISymbol, size_t> tls{};   // same, into tlsVariables
};

std::unique_ptr<ModuleGlobalData> ModuleReader::loadGlobalData() {
    PROFILE("ModuleReader::loadGlobalData");
    PMOD_LOG("--- loadGlobalData ---");

    if (!headerLoaded_) {
        error_ = "File not opened";
        return nullptr;
    }

    if (!loadTypes()) return nullptr;
    // Internal globals' names/types live in the INTERNAL partitions -- append
    // them, else their names resolve to the empty string and linking their data
    // (init nodes, offsets) fails.
    if (!loadInternalStrings()) return nullptr;
    if (!loadInternalTypes())   return nullptr;

    auto result = std::make_unique<ModuleGlobalData>();
    if (!readRodataSection(result->rodataEntries, result->rodataBytes)) return nullptr;

    if (!loadDataSection(*result)) return nullptr;

    // Re-parse interface section globals to reconstruct GlobalVariable entries
    auto* ifaceSec = findSection(SECTION_INTERFACE);
    if (!ifaceSec) {
        PMOD_LOG("  No interface section, no globals to reconstruct");
        return result;
    }

    readPos_ = ifaceSec->offset;

    InterfaceHeader ifaceHeader;
    if (!read(ifaceHeader)) return nullptr;

    GlobalLayoutIndex layout;
    indexTemplateGlobals(*result, layout);

    if (!skipInterfaceBeforeGlobals(ifaceHeader)) return nullptr;

    // Read exported globals.
    for (uint32_t i = 0; i < ifaceHeader.globalCount; i++) {
        GlobalEntry entry;
        if (!read(entry)) return nullptr;
        mergeGlobalEntry(*result, layout, entry);
    }

    if (!skipInterfaceAfterGlobals(ifaceHeader)) return nullptr;

    mergeInternalGlobals(*result, layout);

    PMOD_LOG("  Reconstructed " << result->variables.size() << " global variables");
    return result;
}

// Load SECTION_DATA (DataSectionHeader + raw bytes) into result; false (error_ set) on failure.
bool ModuleReader::loadDataSection(ModuleGlobalData& result) {
    // Load SECTION_DATA (DataSectionHeader + raw bytes)
    auto* dataSec = findSection(SECTION_DATA);
    if (dataSec && dataSec->size > 0) {
        if (!sectionInBounds(dataSec, "Data section")) return false;
        readPos_ = dataSec->offset;

        DataSectionHeader dataHeader;
        if (!read(dataHeader)) return false;

        result.totalSize = dataHeader.totalSize;
        result.tlsTotalSize = dataHeader.tlsTotalSize;

        if (dataHeader.initialDataSize > 0) {
            if (readPos_ + dataHeader.initialDataSize > size_) {
                error_ = "Data section initial data extends past end of file";
                return false;
            }
            result.initialData.resize(dataHeader.initialDataSize);
            std::memcpy(result.initialData.data(),
                         base_ + readPos_,
                         dataHeader.initialDataSize);
        }
        PMOD_LOG("  Loaded data section: totalSize=" << result.totalSize
                 << " initialDataSize=" << dataHeader.initialDataSize);
    }
    return true;
}

// Authoritative module-own global LAYOUT from SECTION_TEMPLATE_GLOBALS into result, indexed by
// name in `layout`.
void ModuleReader::indexTemplateGlobals(ModuleGlobalData& result, GlobalLayoutIndex& layout) {
    // Authoritative module-own global LAYOUT (offset/size for every module-own
    // global) comes from SECTION_TEMPLATE_GLOBALS, not the interface. Populate
    // result->variables from it and index by name so the exported (INTERFACE) +
    // internal (INTERNAL_META) reads below merge in isConst / externInit /
    // init-AST by name, without duplicating entries or depending on offsets the
    // interface does not carry. Present in the
    // interface-only publish too, where it (with SECTION_DATA) is the whole record.
    forEachTemplateGlobal([&](const DependencyGlobalEntry& dg) {
        GlobalVariable gv;
        gv.name = getString(dg.nameStringId);
        gv.type = resolveTypeId(dg.typeId);
        gv.offset = dg.offset;
        gv.size = dg.size;
        gv.isConst = dg.isConst != 0;
        gv.externInitName = dg.externInitNameStringId != 0
            ? getString(dg.externInitNameStringId) : ISymbol();
        gv.isThreadlocal = dg.isThreadlocal != 0;
        gv.runtimeInit = dg.runtimeInit != 0;
        if (gv.isThreadlocal) {
            // Threadlocals go to their own list: their offset is into
            // the module's TLS segment, so mixing them into
            // `variables` would have the globals resolver read them at
            // the same number in the wrong buffer. Deliberately NOT in
            // ownGlobalIdx either -- the exported/internal merge passes
            // below are about data-segment layout.
            layout.tls[gv.name] = result.tlsVariables.size();
            result.tlsVariables.push_back(std::move(gv));
            return;
        }
        layout.own[gv.name] = result.variables.size();
        result.variables.push_back(std::move(gv));
    });
}

// One GlobalEntry just read (exported or internal): its init AST blob follows it. Merge its
// semantic fields (type/isConst/externInit) and init AST into the layout entry from
// SECTION_TEMPLATE_GLOBALS by name -- the GlobalEntry's own offset/size are only used for a
// legacy pmod without template-globals, which pushes it standalone.
//
// A THREADLOCAL merges into tlsVariables, never variables. Falling through to the
// data-global path would push it into the globals segment, and every reference would lower
// to GLOBAL_ADDR against a buffer it has no slot in -- visible only once the owning function
// is inlined into a consumer, because a non-inlined call keeps using the module's own
// correctly-compiled body.
void ModuleReader::mergeGlobalEntry(ModuleGlobalData& result, GlobalLayoutIndex& layout, const GlobalEntry& entry) {
    ISymbol gname = getString(entry.nameStringId);
    std::unique_ptr<Node> initNode;
    if (entry.initAstBlobSize > 0) {
        const uint8_t* blobStart = base_ + readPos_;
        size_t blobOffset = 0;
        initNode = Node::deserialize(blobStart, blobOffset, entry.initAstBlobSize, astCtx_);
        readPos_ += entry.initAstBlobSize;
    }

    if (entry.isThreadlocal != 0) {
        auto tit = layout.tls.find(gname);
        if (tit != layout.tls.end()) {
            GlobalVariable& gv = result.tlsVariables[tit->second];
            gv.type = resolveTypeId(entry.typeId);
            gv.isThreadlocal = true;
        } else {
            GlobalVariable gv;
            gv.name = gname;
            gv.type = resolveTypeId(entry.typeId);
            gv.offset = entry.offset;
            gv.size = entry.size;
            gv.isThreadlocal = true;
            layout.tls[gname] = result.tlsVariables.size();
            result.tlsVariables.push_back(std::move(gv));
        }
        return;
    }

    const ISymbol externInit = entry.externInitNameStringId != 0
        ? getString(entry.externInitNameStringId) : ISymbol();
    auto it = layout.own.find(gname);
    if (it != layout.own.end()) {
        GlobalVariable& gv = result.variables[it->second];
        gv.type = resolveTypeId(entry.typeId);
        gv.isConst = entry.isConst != 0;
        gv.externInitName = externInit;
        if (initNode) gv.initNode = std::move(initNode);
    } else {
        GlobalVariable gv;
        gv.name = gname;
        gv.type = resolveTypeId(entry.typeId);
        gv.isConst = entry.isConst != 0;
        gv.offset = entry.offset;
        gv.size = entry.size;
        gv.externInitName = externInit;
        gv.initNode = std::move(initNode);
        result.variables.push_back(std::move(gv));
    }
}

// Skip the interface entries between the header and the exported globals; false when the
// data runs out.
bool ModuleReader::skipInterfaceBeforeGlobals(const InterfaceHeader& ifaceHeader) {
    // Skip functions
    for (uint32_t i = 0; i < ifaceHeader.functionCount; i++) {
        FunctionEntry entry;
        if (!read(entry)) return false;
        for (uint16_t p = 0; p < entry.paramCount; p++) {
            ParamEntry param;
            if (!read(param)) return false;
        }
    }

    // Skip structs
    for (uint32_t i = 0; i < ifaceHeader.structCount; i++) {
        StructEntry entry;
        if (!read(entry)) return false;
    }

    // Skip enums
    for (uint32_t i = 0; i < ifaceHeader.enumCount; i++) {
        EnumEntry entry;
        if (!read(entry)) return false;
    }

    // Skip actors
    for (uint32_t i = 0; i < ifaceHeader.actorCount; i++) {
        ActorEntry entry;
        if (!read(entry)) return false;
        for (uint16_t p = 0; p < entry.paramCount; p++) {
            ParamEntry param;
            if (!read(param)) return false;
        }
    }
    return true;
}

// Skip the interface entries after the exported globals, up to the end of the section's
// entries; false when the data runs out.
bool ModuleReader::skipInterfaceAfterGlobals(const InterfaceHeader& ifaceHeader) {
    // Skip extern declarations to reach internal globals
    for (uint32_t i = 0; i < ifaceHeader.externCount; i++) {
        ExternDllEntry dllEntry;
        if (!read(dllEntry)) return false;
        for (uint32_t f = 0; f < dllEntry.functionCount; f++) {
            ExternFunctionEntry fnEntry;
            if (!read(fnEntry)) return false;
            readPos_ += fnEntry.paramCount * sizeof(uint32_t);  // Skip param type IDs
        }
    }

    // Skip operator syntax entries
    for (uint32_t i = 0; i < ifaceHeader.operatorSyntaxCount; i++) {
        OperatorSyntaxEntry entry;
        if (!read(entry)) return false;
    }

    // Skip sigil literal entries
    for (uint32_t i = 0; i < ifaceHeader.literalSigilCount; i++) {
        LiteralSigilEntry entry;
        if (!read(entry)) return false;
    }

    // Skip #typesuffix entries (same relative position as the main read)
    for (uint32_t i = 0; i < ifaceHeader.typeSuffixCount; i++) {
        TypeSuffixEntry entry;
        if (!read(entry)) return false;
    }

    // Skip #on_register hooks, each entry followed by its signature
    ModuleShape::StoredSignaturePattern skipped;
    for (uint32_t i = 0; i < ifaceHeader.registryHookCount; i++) {
        RegistryHookEntry entry;
        if (!read(entry) || !readSignaturePattern(skipped)) return false;
    }

    // Skip `#trait ... requires` declarations, each entry followed by its signatures
    for (uint32_t i = 0; i < ifaceHeader.traitRequirementsCount; i++) {
        TraitRequirementsEntry entry;
        if (!read(entry)) return false;
        for (uint32_t f = 0; f < entry.functionCount; f++)
            if (!readSignaturePattern(skipped)) return false;
    }

    // Skip trait entries
    for (uint32_t i = 0; i < ifaceHeader.traitCount; i++) {
        TraitEntry entry;
        if (!read(entry)) return false;
    }

    // Skip trait association entries
    for (uint32_t i = 0; i < ifaceHeader.traitAssocCount; i++) {
        TraitAssocEntry entry;
        if (!read(entry)) return false;
    }
    return true;
}

// Merge the internal (non-exported) globals from SECTION_INTERNAL_META into result; readPos_
// is restored.
void ModuleReader::mergeInternalGlobals(ModuleGlobalData& result, GlobalLayoutIndex& layout) {
    // Internal (non-exported) globals live in SECTION_INTERNAL_META. Seek
    // there and deserialize their init blobs into result. Absent
    // for an interface-only publish, whose template-globals entries already
    // carry the layout, isConst and extern init.
    if (const auto* metaSec = findSection(SECTION_INTERNAL_META)) {
        size_t savedPos = readPos_;
        readPos_ = metaSec->offset;
        InternalMetaHeader metaHeader;
        if (read(metaHeader)) {
            for (uint32_t i = 0; i < metaHeader.globalCount; i++) {
                GlobalEntry entry;
                if (!read(entry)) break;
                mergeGlobalEntry(result, layout, entry);
            }
        }
        readPos_ = savedPos;
    }
}

// One block's header facts, as decodeFunctionAt's pass 1 scans them.
struct DecodedBlockInfo {
    ISymbol label{};
    uint32_t instructionCount = 0;
    uint16_t successorCount = 0;
    uint16_t predecessorCount = 0;
    size_t instrDataOffset = 0;   // offset in blockData where instructions start
    size_t instrDataEnd = 0;      // offset after instructions
    bool alignLoopHeader = false;     // BlockLayout loop-align marks; block FLAGS, so
    bool alignLoopMultiExit = false;  // they need carrying explicitly (see module_format.h)
    bool alignJumpTarget = false;
    uint32_t alignLoopId = 0;
};

// Create all blocks from the scanned headers; blockPtrs gets each block's address in order.
void createDecodedBlocks(Function& func, const std::vector<DecodedBlockInfo>& blockInfos,
                         std::vector<BasicBlock*>& blockPtrs) {
    for (auto& info : blockInfos) {
        auto block = std::make_unique<BasicBlock>(info.label);
        block->alignLoopHeader = info.alignLoopHeader;
        block->alignLoopMultiExit = info.alignLoopMultiExit;
        block->alignJumpTarget = info.alignJumpTarget;
        block->alignLoopId = info.alignLoopId;
        blockPtrs.push_back(block.get());
        func.blocks.push_back(std::move(block));
    }
}

std::unique_ptr<Function> ModuleReader::decodeFunctionAt(const SectionEntry* sec, uint32_t fi) {
    IRFunctionEntry fnEntry;
    if (!read(fnEntry)) return nullptr;

    auto func = makeFunctionFromEntry(fnEntry, fi);

    // Read params and paramVirtRegs
    if (!readFunctionParams(*func, fnEntry)) return nullptr;

	// Instructions reference blocks, so every block exists (empty) before any
	// instruction is deserialized.
	std::vector<BasicBlock*> blockPtrs;
	blockPtrs.reserve(fnEntry.blockCount);

	// Save the position where block data starts
	size_t blocksStart = readPos_;

	if (!readFirstPassBlocks(*func, blockPtrs, fnEntry)) return nullptr;

	// Discard that pass and rewind: the blocks are decoded from a byte view below.
	func->blocks.clear();
	blockPtrs.clear();
	readPos_ = blocksStart;

	// Read the entire block section into a byte buffer for random access
	size_t sectionEnd = sec->offset + sec->size;
	size_t blockDataSize = sectionEnd - readPos_;
	const uint8_t* blockData = base_ + readPos_;
	size_t localOffset = 0;

	// Two passes over the block data:
	// Pass 1: scan the block headers to create empty blocks
	// Pass 2: deserialize instructions with block pointers available
	std::vector<DecodedBlockInfo> blockInfos;
	blockInfos.reserve(fnEntry.blockCount);

	if (!scanBlockHeaders(blockData, blockDataSize, fnEntry.blockCount, localOffset, blockInfos)) return nullptr;

	// Create all blocks
	createDecodedBlocks(*func, blockInfos, blockPtrs);

	if (!decodeBlockInstructions(blockData, blockDataSize, blockInfos, blockPtrs)) return nullptr;

	if (!readAsmBlockPayloads(*func, blockData, blockDataSize, localOffset)) return nullptr;
	if (!readSuspendPoints(*func, blockData, blockDataSize, localOffset)) return nullptr;

	// Set entry block
	if (!func->blocks.empty()) {
		func->entryBlock = func->blocks[0].get();
	}

	// Advance readPos_ past all block data
	readPos_ = blocksStart + localOffset;

    return func;
}

// The Function shell for a decoded IRFunctionEntry: name, return type, frame facts, flags, module.
std::unique_ptr<Function> ModuleReader::makeFunctionFromEntry(const IRFunctionEntry& fnEntry, uint32_t fi) {
    ISymbol fnName = getString(fnEntry.nameStringId);
    TypeInfo::ConstPointer retType = resolveTypeId(fnEntry.returnTypeId);

    PMOD_LOG("  Function[" << fi << "]: '" << fnName.c_str()
             << "' params=" << fnEntry.paramCount
             << " blocks=" << fnEntry.blockCount
             << " regs=" << fnEntry.frameNumRegisters
             << " hiddenRetPtrVReg=" << fnEntry.hiddenRetPtrVReg);

    auto func = std::make_unique<Function>(fnName, retType);
    func->frameNumRegisters = fnEntry.frameNumRegisters;
    func->stackSize = fnEntry.stackSize;
    func->clobberMaskComputed = (fnEntry.flags & kIRFunctionEntryFlag_ClobberComputed) != 0;
    func->clobberMask.lo = uint64_t{fnEntry.clobberMask[0]} | (uint64_t{fnEntry.clobberMask[1]} << 32);
    func->clobberMask.hi = uint64_t{fnEntry.clobberMask[2]} | (uint64_t{fnEntry.clobberMask[3]} << 32);
    func->hiddenRetPtrVReg = vregUnpack(fnEntry.hiddenRetPtrVReg);
    func->aggRetSlotVReg = vregUnpack(fnEntry.aggRetSlotVReg);
    func->spawnStackKB = static_cast<int32_t>(fnEntry.spawnStackKB);
    func->spawnedAtDefault = (fnEntry.flags & kIRFunctionEntryFlag_SpawnedAtDefault) != 0;
    // Restore the frame-pointer-omission decision the pmod was built
    // under: pmods baked for one frame shape can't be run by a host
    // running the other.
    func->useRspAddressing =
        (fnEntry.flags & kIRFunctionEntryFlag_UseRspAddressing) != 0;
    // Restore its kind, or an imported body comes back as Regular: isActor() false for every
    // module-defined actor on the consumer side, a served lambda taken for a function with a
    // declaration -- module-only wrongness, invisible to script-compiled code.
    func->kind = func->kind | kindOfEntryFlags(fnEntry.flags);
    func->homeSource = (fnEntry.flags & kIRFunctionEntryFlag_HomeSource) != 0;
    if ((fnEntry.flags & kIRFunctionEntryFlag_InlineHotOnly) && (fnEntry.flags & kIRFunctionEntryFlag_Inline))
        throw std::runtime_error("loadIRFunction: both inline verdict bits set");
    func->inlineVerdict = (fnEntry.flags & kIRFunctionEntryFlag_Inline)        ? Function::InlineVerdict::Inline
                        : (fnEntry.flags & kIRFunctionEntryFlag_InlineHotOnly) ? Function::InlineVerdict::HotOnly
                                                                               : Function::InlineVerdict::None;
    func->bodyOrigin = "read";
    if (fnEntry.flags & kIRFunctionEntryFlag_SuspendFacts) {
        func->set(Function::ActorFact::Served, true);
        func->set(Function::ActorFact::PipelinedMaySuspend, (fnEntry.flags & kIRFunctionEntryFlag_MaySuspend) != 0);
        func->set(Function::ActorFact::PipelinedMaySuspendInActor,
                  (fnEntry.flags & kIRFunctionEntryFlag_MaySuspendInActor) != 0);
        func->set(Function::ActorFact::InertForActors, (fnEntry.flags & kIRFunctionEntryFlag_InertForActors) != 0);
    }
    if (fnEntry.moduleStringId != 0) {
        func->module = getString(fnEntry.moduleStringId);
    }
    return func;
}

// Read the function's params and paramVirtRegs; false when the data runs out.
bool ModuleReader::readFunctionParams(Function& func, const IRFunctionEntry& fnEntry) {
    // Read params
    func.params.reserve(fnEntry.paramCount);
    for (uint16_t p = 0; p < fnEntry.paramCount; p++) {
        ParamEntry pe;
        if (!read(pe)) return false;
        func.params.push_back({getString(pe.nameStringId), resolveTypeId(pe.typeId)});
    }

    // Read paramVirtRegs
    func.paramVirtRegs.resize(fnEntry.paramVRegCount);
    for (uint32_t p = 0; p < fnEntry.paramVRegCount; p++) {
        uint32_t packed;
        if (!read(packed)) return false;
        func.paramVirtRegs[p] = vregUnpack(packed);
    }
    return true;
}

// decodeFunctionAt's abandoned first pass (it breaks after the first block); false when
// the first block header cannot be read.
bool ModuleReader::readFirstPassBlocks(Function& func, std::vector<BasicBlock*>& blockPtrs,
                                       const IRFunctionEntry& fnEntry) {
    for (uint32_t bi = 0; bi < fnEntry.blockCount; bi++) {
        IRBlockEntry blkEntry;
        if (!read(blkEntry)) return false;

        ISymbol label = getString(blkEntry.labelStringId);
        auto block = std::make_unique<BasicBlock>(label);
        blockPtrs.push_back(block.get());
        func.blocks.push_back(std::move(block));

        // Variable-length instructions cannot be skipped without decoding them.
        for (uint32_t ii = 0; ii < blkEntry.instructionCount; ii++) {
        }

        // Only the first header is read: the caller decodes every block from a
        // byte view instead.
        break;
    }
    return true;
}

// Pass 1 of decodeFunctionAt: walk the block headers in blockData, appending one
// DecodedBlockInfo each and advancing localOffset past each block's edges.
bool ModuleReader::scanBlockHeaders(const uint8_t* blockData, size_t blockDataSize, uint32_t blockCount,
                                    size_t& localOffset, std::vector<DecodedBlockInfo>& blockInfos) {
    // Pass 1: walk block headers to discover (label, instrDataOffset,
    // instrDataEnd) for every block. The serialized format stores
    // blkEntry.instructionBytes -- the byte length of the variable-
    // length instruction stream -- so we advance localOffset directly
    // and avoid re-deserializing every instruction to /dev/null just
    // to find block boundaries.
    for (uint32_t bi = 0; bi < blockCount; bi++) {
        if (localOffset + sizeof(IRBlockEntry) > blockDataSize) {
            error_ = "Unexpected end of block data";
            return false;
        }
        IRBlockEntry blkEntry;
        std::memcpy(&blkEntry, blockData + localOffset, sizeof(IRBlockEntry));
        localOffset += sizeof(IRBlockEntry);

        DecodedBlockInfo info;
        info.label = getString(blkEntry.labelStringId);
        info.instructionCount = blkEntry.instructionCount;
        info.successorCount = blkEntry.successorCount;
        info.predecessorCount = blkEntry.predecessorCount;
        info.instrDataOffset = localOffset;
        info.instrDataEnd = localOffset + blkEntry.instructionBytes;
        info.alignLoopHeader = (blkEntry.alignLoopHeader != 0);
        info.alignLoopMultiExit = (blkEntry.alignLoopMultiExit != 0);
        info.alignJumpTarget = (blkEntry.alignJumpTarget != 0);
        info.alignLoopId = blkEntry.alignLoopId;

        if (info.instrDataEnd > blockDataSize) {
            error_ = "Block instruction stream extends past block data";
            return false;
        }
        localOffset = info.instrDataEnd
            + blkEntry.successorCount * sizeof(uint32_t)
            + blkEntry.predecessorCount * sizeof(uint32_t);

        blockInfos.push_back(info);
    }
    return true;
}

// Pass 2 of decodeFunctionAt: deserialize every block's instructions and edges against the
// real block pointers; false (error_ set) on malformed data.
bool ModuleReader::decodeBlockInstructions(const uint8_t* blockData, size_t blockDataSize,
                                           const std::vector<DecodedBlockInfo>& blockInfos,
                                           std::vector<BasicBlock*>& blockPtrs) {
    // Callbacks for instruction deserialization
    auto getStr = [this](uint32_t id) -> ISymbol { return getString(id); };
    auto resType = [this](uint32_t id) -> TypeInfo::ConstPointer { return resolveTypeId(id); };
    auto resCallable = [this](ISymbol qualifiedName) -> const CallableInfo* {
        return callables_.resolveCallName(qualifiedName);
    };

    // Pass 2: deserialize instructions with real block pointers
    try {
        for (uint32_t bi = 0; bi < blockInfos.size(); bi++) {
            auto& info = blockInfos[bi];
            auto* block = blockPtrs[bi];

            size_t instrOffset = info.instrDataOffset;
            block->instructions.reserve(info.instructionCount);
            for (uint32_t ii = 0; ii < info.instructionCount; ii++) {
                Instruction instr = deserializeInstruction(
                    blockData, instrOffset, blockDataSize,
                    getStr, resType, blockPtrs, resCallable);
                block->instructions.push_back(std::move(instr));
            }

            // Read successor indices
            size_t edgeOffset = info.instrDataEnd;
            for (uint16_t si = 0; si < info.successorCount; si++) {
                uint32_t succIdx;
                std::memcpy(&succIdx, blockData + edgeOffset, sizeof(uint32_t));
                edgeOffset += sizeof(uint32_t);
                if (succIdx < blockPtrs.size()) {
                    block->successors.push_back(blockPtrs[succIdx]);
                }
            }

            // Read predecessor indices
            for (uint16_t pi = 0; pi < info.predecessorCount; pi++) {
                uint32_t predIdx;
                std::memcpy(&predIdx, blockData + edgeOffset, sizeof(uint32_t));
                edgeOffset += sizeof(uint32_t);
                if (predIdx < blockPtrs.size()) {
                    block->predecessors.push_back(blockPtrs[predIdx]);
                }
            }
        }
    } catch (const std::runtime_error& e) {
        error_ = std::string("IR deserialization error (pass 2): ") + e.what();
        return false;
    }
    return true;
}

// The function's ASM_BLOCK payloads, read at localOffset (advanced past them); false
// (error_ set) on malformed data.
bool ModuleReader::readAsmBlockPayloads(Function& func, const uint8_t* blockData, size_t blockDataSize,
                                        size_t& localOffset) {
    // ASM_BLOCK payloads. Emitted right after the
    // block table by module_writer. Payload i indexes back to the
    // ASM_BLOCK instructions' asmBlockPayloadIdx already
    // deserialized above via ENC_ASM_BLOCK.
    try {
        uint32_t payloadCount = 0;
        if (localOffset + sizeof(uint32_t) > blockDataSize) {
            error_ = "Unexpected end of block data reading ASM payload count";
            return false;
        }
        std::memcpy(&payloadCount, blockData + localOffset, sizeof(uint32_t));
        localOffset += sizeof(uint32_t);
        func.asmBlockPayloads.reserve(payloadCount);
        for (uint32_t pi = 0; pi < payloadCount; ++pi) {
            if (localOffset + sizeof(uint32_t) > blockDataSize) {
                error_ = "Unexpected end of block data reading ASM payload size";
                return false;
            }
            uint32_t sz = 0;
            std::memcpy(&sz, blockData + localOffset, sizeof(uint32_t));
            localOffset += sizeof(uint32_t);
            if (localOffset + sz > blockDataSize) {
                error_ = "ASM payload bytes extend past block data";
                return false;
            }
            size_t plOff = 0;
            AsmBlockPayload p = deserializeAsmBlockPayload(
                blockData + localOffset, plOff, sz);
            localOffset += sz;
            PMOD_LOG("  ASM payload read fn='" << func.name.c_str()
                     << "' idx=" << pi << " sz=" << sz
                     << " nInstr=" << p.instructions.size());
            func.asmBlockPayloads.push_back(std::move(p));
        }
    } catch (const std::runtime_error& e) {
        error_ = std::string("IR deserialization error (ASM payloads): ") + e.what();
        return false;
    }
    return true;
}

// The suspend points module_writer emits after the ASM payloads: what the function's frame
// destructor is synthesized from wherever the body is served, not only where it was built.
bool ModuleReader::readSuspendPoints(Function& func, const uint8_t* blockData, size_t blockDataSize,
                                     size_t& localOffset) {
    auto take = [&](void* out, size_t n) {
        if (localOffset + n > blockDataSize) return false;
        std::memcpy(out, blockData + localOffset, n);
        localOffset += n;
        return true;
    };
    uint32_t pointCount = 0;
    if (!take(&pointCount, sizeof pointCount)) {
        error_ = "Unexpected end of block data reading the suspend point count";
        return false;
    }
    func.suspendPoints.reserve(pointCount);
    for (uint32_t i = 0; i < pointCount; ++i) {
        Function::SuspendPoint pt;
        uint32_t slotCount = 0;
        if (!take(&pt.suspendId, sizeof pt.suspendId) || !take(&slotCount, sizeof slotCount)) {
            error_ = "Unexpected end of block data reading a suspend point";
            return false;
        }
        pt.liveSlots.reserve(slotCount);
        for (uint32_t k = 0; k < slotCount; ++k) {
            Function::SuspendLiveSlot slot;
            uint32_t typeId = 0;
            if (!take(&slot.stackOffset, sizeof slot.stackOffset) || !take(&typeId, sizeof typeId)) {
                error_ = "Unexpected end of block data reading a suspend point's live slot";
                return false;
            }
            slot.type = resolveTypeId(typeId);
            pt.liveSlots.push_back(slot);
        }
        func.suspendPoints.push_back(std::move(pt));
    }
    return true;
}

// Idempotently load strings/types + read the IRHeader and the per-function
// index. Shared by loadIR (sequential decode) and standalone loadIRFunction (indexed
// seek). The irIndexLoaded_ guard means a later loadIR after a lazy loadIRFunction is
// a cheap no-op (the file bytes + strings/types are already resident).
bool ModuleReader::ensureIRIndexLoaded() {
    if (irIndexLoaded_) return true;
    if (!headerLoaded_) { error_ = "File not opened"; return false; }
    if (!loadTypes()) return false;
    // The IR -- and its per-function index nameStringIds -- reference the INTERNAL
    // string/type partitions, so append them before reading any IR.
    if (!loadInternalStrings()) return false;
    if (!loadInternalTypes())   return false;

    auto* sec = findSection(SECTION_IR);
    if (!sec) { error_ = "Missing IR section"; return false; }
    if (!sectionInBounds(sec, "IR section")) return false;

    readPos_ = sec->offset;
    if (!read(irHeaderCache_)) return false;

    PMOD_LOG("  functionCount=" << irHeaderCache_.functionCount
             << " initIdx=" << irHeaderCache_.initFunctionIndex
             << " mainIdx=" << irHeaderCache_.mainFunctionIndex);

    // The per-function index sits between IRHeader and the first record.
    irFuncIndex_.clear();
    irFuncIndexByName_.clear();
    irFuncIndex_.reserve(irHeaderCache_.functionCount);
    for (uint32_t i = 0; i < irHeaderCache_.functionCount; ++i) {
        IRFuncIndexEntry idx;
        if (!read(idx)) return false;
        irFuncIndexByName_[getString(idx.nameStringId)] = irFuncIndex_.size();
        irFuncIndex_.push_back(idx);
    }
    irIndexLoaded_ = true;
    return true;
}

std::unique_ptr<IR> ModuleReader::loadIR() {
    PROFILE("ModuleReader::loadIR");
    PMOD_LOG("--- loadIR ---");

    if (!ensureIRIndexLoaded()) return nullptr;
    const IRHeader& irHeader = irHeaderCache_;

    auto ir = std::make_unique<IR>(ctx_);
    if (irHeader.functionCount == 0) return ir;

    auto* sec = findSection(SECTION_IR);   // bounds decodeFunctionAt's block reads
    // Function by its index in the pmod, for the role functions below.
    std::vector<Function*> byIndex(irHeader.functionCount, nullptr);
    for (uint32_t fi = 0; fi < irHeader.functionCount; fi++) {
        const IRFuncIndexEntry& idx = irFuncIndex_[fi];
        // Seek every record: ensureIRIndexLoaded may have been a cached no-op.
        readPos_ = static_cast<size_t>(sec->offset) + idx.offset;
        auto func = decodeFunctionAt(sec, fi);
        if (!func) return nullptr;
        byIndex[fi] = func.get();
        ir->functions.push_back(std::move(func));
    }
    auto roleFunction = [&](uint32_t fi) -> Function* {
        return (fi != UINT32_MAX && fi < byIndex.size()) ? byIndex[fi] : nullptr;
    };

    ir->initFunction = roleFunction(irHeader.initFunctionIndex);
    ir->mainFunction = roleFunction(irHeader.mainFunctionIndex);
    // Each imported module's compiled __phorm_fini / __phorm_thaw is served into
    // the consumer (serveDepInitFunctions). Without restoring these, an imported
    // module's globals are constructed by the served __phorm_init but never torn
    // down / freeze-materialized -> leak.
    ir->finiFunction = roleFunction(irHeader.finiFunctionIndex);
    ir->thawFunction = roleFunction(irHeader.thawFunctionIndex);
    // #on_entry / #on_exit: restore so serveDepInitFunctions can chain each imported
    // module's __phorm_entry / __phorm_exit into the consumer's real-run path.
    ir->entryFunction = roleFunction(irHeader.entryFunctionIndex);
    ir->exitFunction = roleFunction(irHeader.exitFunctionIndex);
    ir->tlsDtorFunction = roleFunction(irHeader.tlsDtorFunctionIndex);

    // Validation (LAZY_IR_VERIFY): re-decode each function through the
    // index-seek loadIRFunction path and confirm it structurally matches the
    // sequential decode. This checks the per-function offsets/sizes are
    // correct. Off by default (doubles decode work); non-PHORM env var so raw
    // getenv works.
    static const bool lazyIrVerify = kLazyIrVerify.asBool();
    if (lazyIrVerify) {
        for (const auto& f : ir->functions) {
            if (!f) continue;
            auto lazy = loadIRFunction(f->name);
            auto bad = [&](const char* why) {
                throw std::runtime_error(std::string("LAZY_IR_VERIFY: ") + why +
                    " for '" + f->name.c_str() + "'");
            };
            if (!lazy) bad("loadIRFunction returned null");
            if (lazy->name != f->name) bad("name differs");
            if (lazy->params.size() != f->params.size()) bad("param count differs");
            if (lazy->blocks.size() != f->blocks.size()) bad("block count differs");
            for (size_t bi = 0; bi < f->blocks.size(); ++bi) {
                if (lazy->blocks[bi]->instructions.size() !=
                    f->blocks[bi]->instructions.size())
                    bad("block instruction count differs");
            }
        }
    }

    PMOD_LOG("IR loaded successfully: " << ir->functions.size() << " functions");
    return ir;
}

bool ModuleReader::loadImageIndex(ImageIndex& out) {
    if (!headerLoaded_) { error_ = "File not opened"; return false; }
    // Index names and home modules are in the INTERNAL string partition too.
    if (!loadInternalStrings()) return false;
    auto* sec = findSection(SECTION_IR);
    if (!sec) { error_ = "Missing IR section"; return false; }
    if (!sectionInBounds(sec, "IR section")) return false;
    readPos_ = sec->offset;
    IRHeader header;
    if (!read(header)) return false;
    out.functions.clear();
    out.functions.reserve(header.functionCount);
    for (uint32_t i = 0; i < header.functionCount; ++i) {
        IRFuncIndexEntry idx;
        if (!read(idx)) return false;
        out.functions.push_back({getString(idx.nameStringId),
                                 idx.moduleStringId ? getString(idx.moduleStringId) : ISymbol(),
                                 idx.size});
    }
    auto role = [&](uint32_t fi) {
        return fi < out.functions.size() ? out.functions[fi].name : ISymbol();
    };
    out.init = role(header.initFunctionIndex);
    out.thaw = role(header.thawFunctionIndex);
    out.fini = role(header.finiFunctionIndex);
    out.entry = role(header.entryFunctionIndex);
    out.exit = role(header.exitFunctionIndex);
    out.tlsDtor = role(header.tlsDtorFunctionIndex);
    return true;
}

// A one-function IR (a spec-store payload): decode that function, or fail.
std::unique_ptr<Function> ModuleReader::loadSoleIRFunction() {
    if (!ensureIRIndexLoaded()) return nullptr;
    if (irFuncIndex_.size() != 1) {
        error_ = "expected exactly one IR function, found " + std::to_string(irFuncIndex_.size());
        return nullptr;
    }
    return loadIRFunction(getString(irFuncIndex_[0].nameStringId));
}

// Decode a single function by its (canonical) name via the per-function index
// (seek), reusing decodeFunctionAt. Standalone: ensureIRIndexLoaded loads strings/types
// + the index on first use, so this works without a prior loadIR(). Returns nullptr if
// the name isn't in this module or on malformed data.
std::unique_ptr<Function> ModuleReader::loadIRFunction(ISymbol name) {
    if (!ensureIRIndexLoaded()) return nullptr;
    auto* sec = findSection(SECTION_IR);
    if (!sec) { error_ = "Missing IR section"; return nullptr; }
    auto it = irFuncIndexByName_.find(name);
    if (it == irFuncIndexByName_.end()) return nullptr;   // not in this module
    size_t idxPos = it->second;
    const IRFuncIndexEntry& idx = irFuncIndex_[idxPos];
    if (static_cast<size_t>(sec->offset) + idx.offset + idx.size > size_) {
        error_ = "IR function record extends past end of file";
        return nullptr;
    }
    readPos_ = static_cast<size_t>(sec->offset) + idx.offset;
    return decodeFunctionAt(sec, static_cast<uint32_t>(idxPos));
}

// ============================================================================
// Text dump (`--flag dump-pmod=FILE`, tools/pmoddiff.phorm)
// ============================================================================

static const char* dumpSectionName(uint32_t type) {
    switch (type) {
    case SECTION_INTERFACE_STRINGS:     return "INTERFACE_STRINGS";
    case SECTION_INTERFACE_TYPES:       return "INTERFACE_TYPES";
    case SECTION_INTERFACE:             return "INTERFACE";
    case SECTION_DEPENDENCIES:          return "DEPENDENCIES";
    case SECTION_AST:                   return "AST";
    case SECTION_TEMPLATES:             return "TEMPLATES";
    case SECTION_INTERNAL_STRINGS:      return "INTERNAL_STRINGS";
    case SECTION_INTERNAL_TYPES:        return "INTERNAL_TYPES";
    case SECTION_INTERNAL_META:         return "INTERNAL_META";
    case SECTION_TEMPLATE_GLOBALS:      return "TEMPLATE_GLOBALS";
    case SECTION_RODATA:                return "RODATA";
    case SECTION_DATA:                  return "DATA";
    case SECTION_BSS:                   return "BSS";
    case SECTION_IR:                    return "IR";
    case SECTION_DEBUG:                 return "DEBUG";
    case SECTION_FUNCTION_FACTS:        return "FUNCTION_FACTS";
    case SECTION_STATIC_LIBRARY:        return "STATIC_LIBRARY";
    case SECTION_ACTOR_CHARGING:        return "ACTOR_CHARGING";
    case SECTION_BORROW_FACTS:          return "BORROW_FACTS";
    case SECTION_INTERNAL_BORROW_FACTS: return "INTERNAL_BORROW_FACTS";
    case SECTION_STACK_FACTS:           return "STACK_FACTS";
    case SECTION_BUILD_SETTINGS:        return "BUILD_SETTINGS";
    default:                            return nullptr;
    }
}

// A string as one token: backslash, quote and anything unprintable escaped, so a record stays on
// its line.
static std::string dumpQuoted(const char* p, size_t n) {
    std::string out = "\"";
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(p[i]);
        if (c == '\\' || c == '"') { out += '\\'; out += static_cast<char>(c); }
        else if (c >= 0x20 && c < 0x7f) out += static_cast<char>(c);
        else { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", c); out += b; }
    }
    return out + "\"";
}

std::string ModuleReader::dumpText(bool bodies) {
    if (!headerLoaded_) { error_ = "File not opened"; return {}; }
    std::ostringstream out;
    auto hex = [](uint64_t v, int width) {
        char b[24];
        std::snprintf(b, sizeof b, "0x%0*llx", width, static_cast<unsigned long long>(v));
        return std::string(b);
    };
    out << "pmod\t" << (moduleName_.empty() ? "?" : moduleName_.c_str()) << "\n";
    out << "header\tmajorVersion\t" << header_.majorVersion << "\n";
    out << "header\tminorVersion\t" << header_.minorVersion << "\n";
    out << "header\tflags\t" << hex(header_.flags, 8) << "\n";
    out << "header\tsourceHash\t" << hex(header_.sourceHash, 16) << "\n";
    out << "header\tcompilerHash\t" << hex(header_.compilerHash, 16) << "\n";
    out << "header\tinterfaceHash\t" << hex(header_.interfaceHash, 16) << "\n";
    out << "header\tfactsHash\t" << hex(header_.factsHash, 16) << "\n";
    if (const SectionEntry* sec = findSection(SECTION_BUILD_SETTINGS)) {
        if (!sectionInBounds(sec, "build settings")) return {};
        const std::string settings(reinterpret_cast<const char*>(base_ + sec->offset), sec->size);
        out << "header\tsettings\t" << buildSettingsSummary(settings) << "\n";
    }
    out << "header\tsectionCount\t" << header_.sectionCount << "\n";

    // In file order, which is part of the layout; keyed by name for the comparison.
    for (const SectionEntry& sec : sections_) {
        const char* name = dumpSectionName(sec.type);
        const std::string key = name ? name : "TYPE_" + std::to_string(sec.type);
        if (!sectionInBounds(&sec, "section")) return {};
        out << "section\t" << key << "\tsize=" << sec.size << " flags=" << hex(sec.flags, 8)
            << " hash=" << hex(fnv1a64(reinterpret_cast<const char*>(base_ + sec.offset), sec.size), 16) << "\n";
    }

    // The string tables read straight from their bytes (a StringTableHeader, its entries, then the
    // character data), sorted: what each table holds. Their order is the section hash's business.
    for (uint32_t type : {uint32_t(SECTION_INTERFACE_STRINGS), uint32_t(SECTION_INTERNAL_STRINGS)}) {
        const SectionEntry* sec = findSection(static_cast<SectionType>(type));
        if (!sec) continue;
        const uint8_t* p = base_ + sec->offset;
        StringTableHeader th;
        if (sec->size < sizeof th) { error_ = "string table shorter than its header"; return {}; }
        std::memcpy(&th, p, sizeof th);
        const size_t entriesAt = sizeof th, dataAt = entriesAt + size_t(th.count) * sizeof(StringEntry);
        if (dataAt + th.dataSize > sec->size) { error_ = "string table overruns its section"; return {}; }
        std::vector<std::string> strs;
        strs.reserve(th.count);
        for (uint32_t i = 0; i < th.count; ++i) {
            StringEntry e;
            std::memcpy(&e, p + entriesAt + size_t(i) * sizeof e, sizeof e);
            if (size_t(e.offset) + e.length > th.dataSize) { error_ = "string entry overruns its table"; return {}; }
            strs.push_back(dumpQuoted(reinterpret_cast<const char*>(p + dataAt + e.offset), e.length));
        }
        std::sort(strs.begin(), strs.end());
        const char* table = type == SECTION_INTERFACE_STRINGS ? "interface" : "internal";
        for (const std::string& q : strs) out << "string\t" << table << "\t" << q << "\n";
    }

    // The IR's functions: each record's size and hash (its bytes), its home module, and the facts
    // the image's entry for it records.
    const SectionEntry* ir = findSection(SECTION_IR);
    if (!ir) return out.str();
    if (!sectionInBounds(ir, "IR section") || !loadInternalStrings()) return {};
    readPos_ = ir->offset;
    IRHeader irh;
    if (!read(irh)) return {};
    std::vector<IRFuncIndexEntry> index(irh.functionCount);
    for (IRFuncIndexEntry& e : index)
        if (!read(e)) return {};
    std::vector<std::pair<std::string, const IRFuncIndexEntry*>> fns;
    for (const IRFuncIndexEntry& e : index) fns.push_back({getString(e.nameStringId).c_str(), &e});
    std::sort(fns.begin(), fns.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [name, e] : fns) {
        if (size_t(e->offset) + e->size > ir->size) { error_ = "IR record overruns its section"; return {}; }
        const ISymbol mangled = mangledOfCallName(ISymbol::intern(name));
        const std::optional<uint16_t> flags = functionFlagsOf(mangled);
        const BorrowFacts borrow = functionBorrowFactsOf(mangled);
        out << "function\t" << name << "\tmodule=" << (e->moduleStringId ? getString(e->moduleStringId).c_str() : "-")
            << " size=" << e->size
            << " hash=" << hex(fnv1a64(reinterpret_cast<const char*>(base_ + ir->offset + e->offset), e->size), 16)
            << " flags=" << (flags ? hex(*flags, 4) : std::string("-"))
            << " borrow=" << (borrow.known ? "known" : "unknown") << "\n";
    }
    if (!bodies) return out.str();

    // The decoded bodies, rendered as --flag dump-code=ir renders them. Decoding resolves the
    // module's types into this reader's registry; a module whose types reach ones it does not
    // carry cannot be decoded alone, and says so in place of its bodies.
    for (const auto& [name, e] : fns) {
        (void)e;
        std::unique_ptr<Function> f = loadIRFunction(ISymbol::intern(name));
        if (!f) {
            out << "body-error\t" << name << "\t" << dumpQuoted(error_.data(), error_.size()) << "\n";
            continue;
        }
        out << "body\t" << name << "\tstackSize=" << f->stackSize << "\n";
        // The suspend points its frame destructor is built from: each point's id, then each live
        // slot's frame offset and type.
        for (const auto& pt : f->suspendPoints) {
            out << "body\t" << name << "\tsuspend " << pt.suspendId << ":";
            for (const auto& slot : pt.liveSlots)
                out << " " << slot.stackOffset << "=" << (slot.type ? slot.type->name.c_str() : "?");
            out << "\n";
        }
        for (const auto& block : f->blocks) {
            if (!block) continue;
            out << "body\t" << name << "\t" << block->label.c_str() << ":\n";
            for (size_t i = 0; i < block->instructions.size(); ++i)
                out << "body\t" << name << "\t  [" << i << "] " << renderInstr(block->instructions[i]) << "\n";
        }
    }
    return out.str();
}
