#include <inphorm/vreg.h>

#include <stdexcept>
#include <string>

void vregNumberOutOfRange(uint32_t n) {
    throw std::logic_error("VReg: register number " + std::to_string(n) + " exceeds the "
                           + std::to_string(kVRegIdBits) + "-bit id field");
}

void vregWidthInvalid(uint32_t bytes) {
    throw std::logic_error("VReg: no register is " + std::to_string(bytes)
                           + " bytes wide (0, 1, 2, 4, 8, 16, 32 or 64)");
}

void vecWidthInvalid(uint32_t bytes) {
    throw std::logic_error("a vector operation of " + std::to_string(bytes)
                           + " bytes; a vector is 16, 32 or 64");
}

void vregNotPhysical(uint32_t n) {
    throw std::logic_error("VReg: hardware index of register number " + std::to_string(n)
                           + ", which is not a physical register");
}

VReg physByNumber(uint32_t n) {
    for (RegCls c : {RegCls::Gpr, RegCls::Vec, RegCls::Mask})
        if (inRegFile(c, n)) return VReg::phys(c, n);
    throw std::logic_error("physByNumber: register number " + std::to_string(n)
                           + " is not a physical register");
}

uint32_t vregPack(VReg v) {
    return static_cast<uint32_t>(v.id)
         | (static_cast<uint32_t>(v.cls) << 26)
         | (static_cast<uint32_t>(v.widthLog) << 28)
         | (static_cast<uint32_t>(v.isSigned) << 31);
}

VReg vregUnpack(uint32_t bits) {
    VReg v;
    v.id       = bits & kVRegIdMask;
    v.cls      = static_cast<RegCls>((bits >> 26) & 3u);
    v.widthLog = (bits >> 28) & 7u;
    v.isSigned = (bits >> 31) & 1u;
    return v;
}
