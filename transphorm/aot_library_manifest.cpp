#include <transphorm/aot_library_manifest.h>

#include <transphorm/section_bytes.h>

// A u32 count, then each name and one byte of flags: bit 0 maySuspend, bit 1 maySuspendInActor.
static void putOwned(std::vector<uint8_t>& out, const std::vector<AotLibraryManifest::Owned>& owned) {
    sectionPutU32(out, static_cast<uint32_t>(owned.size()));
    for (const AotLibraryManifest::Owned& o : owned) {
        sectionPutString(out, o.name);
        out.push_back(static_cast<uint8_t>((o.maySuspend ? 1 : 0) | (o.maySuspendInActor ? 2 : 0)));
    }
}
static bool readOwned(SectionCursor& c, std::vector<AotLibraryManifest::Owned>& owned) {
    uint32_t n = 0;
    if (!c.u32(n)) return false;
    owned.resize(n);
    for (AotLibraryManifest::Owned& o : owned) {
        uint8_t flags = 0;
        if (!c.string(o.name) || !c.byte(flags)) return false;
        o.maySuspend = (flags & 1) != 0;
        o.maySuspendInActor = (flags & 2) != 0;
    }
    return true;
}

void writeAotLibraryManifest(const AotLibraryManifest& m, std::vector<uint8_t>& out) {
    sectionPutString(out, m.archive);
    out.push_back(m.linksCompiler ? 1 : 0);
    sectionPutList(out, m.required);
    sectionPutList(out, m.ids);
    sectionPutList(out, m.slots);
    sectionPutList(out, m.globals);
    for (const std::string* hook : {&m.init, &m.thaw, &m.entry, &m.exit, &m.fini})
        sectionPutString(out, *hook);
    sectionPutString(out, m.ehFrames);
    sectionPutU64(out, m.compilerHash);
    sectionPutU32(out, static_cast<uint32_t>(m.builtAgainst.size()));
    for (const auto& [module, hash] : m.builtAgainst) {
        sectionPutString(out, module);
        sectionPutU64(out, hash);
    }
    putOwned(out, m.owned);
    sectionPutList(out, m.tls);
    sectionPutU32(out, static_cast<uint32_t>(m.frames.size()));
    for (const auto& [body, dtor] : m.frames) {
        sectionPutString(out, body);
        sectionPutString(out, dtor);
    }
    out.push_back(m.hasCharging ? 1 : 0);
    if (!m.hasCharging) return;
    const AotLibraryManifest::Charging& ch = m.charging;
    sectionPutList(out, ch.versions);
    sectionPutList(out, ch.calledModules);
    out.push_back(ch.callsIndirect ? 1 : 0);
    sectionPutList(out, ch.required);
    sectionPutList(out, ch.ids);
    sectionPutList(out, ch.slots);
    sectionPutString(out, ch.ehFrames);
    putOwned(out, ch.owned);
}

bool readAotLibraryManifest(const uint8_t* data, size_t size, AotLibraryManifest& m,
                            std::string& error) {
    SectionCursor c{data, size};
    uint8_t linksCompiler = 0;
    bool ok = c.string(m.archive) && c.byte(linksCompiler) && c.list(m.required) &&
              c.list(m.ids) && c.list(m.slots) && c.list(m.globals);
    for (std::string* hook : {&m.init, &m.thaw, &m.entry, &m.exit, &m.fini})
        ok = ok && c.string(*hook);
    ok = ok && c.string(m.ehFrames) && c.u64(m.compilerHash);
    uint32_t built = 0;
    ok = ok && c.u32(built);
    if (ok) m.builtAgainst.resize(built);
    for (auto& [module, hash] : m.builtAgainst) ok = ok && c.string(module) && c.u64(hash);
    ok = ok && readOwned(c, m.owned);
    ok = ok && c.list(m.tls);
    uint32_t frames = 0;
    ok = ok && c.u32(frames);
    if (ok) m.frames.resize(frames);
    for (auto& [body, dtor] : m.frames) ok = ok && c.string(body) && c.string(dtor);
    uint8_t hasCharging = 0, callsIndirect = 0;
    ok = ok && c.byte(hasCharging);
    if (ok && hasCharging) {
        AotLibraryManifest::Charging& ch = m.charging;
        ok = c.list(ch.versions) && c.list(ch.calledModules) && c.byte(callsIndirect) &&
             c.list(ch.required) && c.list(ch.ids) && c.list(ch.slots) && c.string(ch.ehFrames) &&
             readOwned(c, ch.owned);
        ch.callsIndirect = callsIndirect != 0;
    }
    m.hasCharging = hasCharging != 0;
    if (!ok || c.left != 0) {
        error = "the static-library section is malformed";
        return false;
    }
    m.linksCompiler = linksCompiler != 0;
    return true;
}
