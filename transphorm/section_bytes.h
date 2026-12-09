#pragma once
// The byte encoding of a pmod's small record sections (a static library's manifest, a charging
// build's record): little-endian integers, length-prefixed strings and lists, and a reading cursor
// that refuses to read past its section's end.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

inline void sectionPutU32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void sectionPutU64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void sectionPutString(std::vector<uint8_t>& out, const std::string& s) {
    sectionPutU32(out, static_cast<uint32_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}
inline void sectionPutList(std::vector<uint8_t>& out, const std::vector<std::string>& list) {
    sectionPutU32(out, static_cast<uint32_t>(list.size()));
    for (const std::string& s : list) sectionPutString(out, s);
}

struct SectionCursor {
    const uint8_t* p;
    size_t         left;
    bool u32(uint32_t& v) {
        if (left < 4) return false;
        std::memcpy(&v, p, 4);
        p += 4;
        left -= 4;
        return true;
    }
    bool u64(uint64_t& v) {
        if (left < 8) return false;
        std::memcpy(&v, p, 8);
        p += 8;
        left -= 8;
        return true;
    }
    bool byte(uint8_t& v) {
        if (left < 1) return false;
        v = *p++;
        --left;
        return true;
    }
    bool string(std::string& s) {
        uint32_t n = 0;
        if (!u32(n) || left < n) return false;
        s.assign(reinterpret_cast<const char*>(p), n);
        p += n;
        left -= n;
        return true;
    }
    bool list(std::vector<std::string>& out) {
        uint32_t n = 0;
        if (!u32(n)) return false;
        out.resize(n);
        for (std::string& s : out)
            if (!string(s)) return false;
        return true;
    }
};
