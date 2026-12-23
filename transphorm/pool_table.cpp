#include <transphorm/pool_table.h>

#include <stdexcept>
#include <string>

// A pack table over lanes of `dwords` dwords (1 or 2) in a vector of eight.
static std::vector<uint8_t> packTable(int dwords) {
    const int lanes = 8 / dwords;
    std::vector<uint8_t> t(static_cast<size_t>(kPackRows) + (size_t{8} << lanes), 0);
    for (int i = 0; i < kPackRows / 2; ++i) t[static_cast<size_t>(i)] = 0xFF;
    for (int mask = 0; mask < 1 << lanes; ++mask) {
        size_t at = static_cast<size_t>(kPackRows + 8 * mask);
        for (int lane = 0; lane < lanes; ++lane)
            if (mask >> lane & 1)
                for (int d = 0; d < dwords; ++d) t[at++] = static_cast<uint8_t>(lane * dwords + d);
    }
    return t;
}

const std::vector<uint8_t>& poolTableBytes(int64_t imm) {
    static const std::vector<uint8_t> dwords = packTable(1);
    static const std::vector<uint8_t> qwords = packTable(2);
    switch (static_cast<PoolTable>(imm)) {
        case PoolTable::PackDwords: return dwords;
        case PoolTable::PackQwords: return qwords;
        default: throw std::logic_error("poolTableBytes: no table " + std::to_string(imm));
    }
}
