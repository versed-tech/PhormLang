#include <inphorm/phys_reg_set.h>

#include <stdexcept>
#include <string>

void physRegSetMaskTooWide(RegCls c, uint32_t hwMask) {
    throw std::logic_error("PhysRegSet: mask " + std::to_string(hwMask) + " has bits past file "
                           + std::to_string(static_cast<uint32_t>(c)) + "'s registers");
}
