#include <transphorm/cfg/pass_registry.h>

#include <stdexcept>

const PassDesc& passDesc(PassId id) {
    static const PassDesc kTable[] = {
#define PASS_ROW_(id, name, phase, viaXform, ck, level) \
        { PassId::id, name, PassPhase::phase, viaXform, ChangeKind::ck, PassLevel::level },
        PASS_LIST(PASS_ROW_)
#undef PASS_ROW_
    };
    return kTable[static_cast<size_t>(id)];
}

bool passPreservesSsa(PassId id) {
    switch (passDesc(id).phase) {
        case PassPhase::Build:
        case PassPhase::SsaOpt:
        case PassPhase::SsaRegalloc:
            return true;
        case PassPhase::MidOpt:
        case PassPhase::OutOfSsa:
        case PassPhase::Lowering:
            return false;
    }
    return false;
}

bool passRunsAt(PassId id, int optLevel) {
    if (optLevel < 0) return true;
    switch (passDesc(id).minLevel) {
        case PassLevel::O0: return true;
        case PassLevel::O1: return optLevel >= 1;
        case PassLevel::O2: return optLevel >= 2;
        case PassLevel::O3: return optLevel >= 3;
        case PassLevel::ByConfig: return true;
    }
    throw std::logic_error("passRunsAt: a PassLevel with no case");
}
