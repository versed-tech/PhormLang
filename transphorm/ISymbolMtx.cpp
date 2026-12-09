#include <transphorm/ISymbolMtx.h>

#include <unordered_map>
#include <vector>
#include <memory>
#include <mutex>          // std::unique_lock (libstdc++ does not pull it in via <shared_mutex>)
#include <shared_mutex>
#include <cstring>
#include <string_view>

namespace {

struct ISymbolMtxPool {
    std::shared_mutex mutex;
    std::unordered_map<std::string_view, uint32_t> map;
    std::vector<const char*> strings;   // Index -> string pointer
    std::vector<uint32_t> lengths;      // Index -> string length

    ISymbolMtxPool() {
        // Index 0 is reserved for empty symbol
        strings.push_back("");
        lengths.push_back(0);
    }

    ISymbolMtx intern(const char* str, size_t len) {
        if (!str || len == 0) return ISymbolMtx();

        std::string_view key(str, len);

        // Fast path: already interned (shared lock)
        {
            std::shared_lock lock(mutex);
            auto it = map.find(key);
            if (it != map.end()) {
                return ISymbolMtx::fromIndex(it->second);
            }
        }

        // Slow path: need to insert (exclusive lock)
        std::unique_lock lock(mutex);

        // Double-check after acquiring exclusive lock
        auto it = map.find(key);
        if (it != map.end()) {
            return ISymbolMtx::fromIndex(it->second);
        }

        // Allocate and copy the string
        char* copy = new char[len + 1];
        std::memcpy(copy, str, len);
        copy[len] = '\0';

        // Assign new index
        uint32_t newIndex = static_cast<uint32_t>(strings.size());
        strings.push_back(copy);
        lengths.push_back(static_cast<uint32_t>(len));

        // Insert into map with string_view pointing to our copy
        map.emplace(std::string_view(copy, len), newIndex);

        return ISymbolMtx::fromIndex(newIndex);
    }

    const char* getString(uint32_t idx) const noexcept {
        // No lock needed - strings array only grows, never shrinks
        if (idx >= strings.size()) return "";
        return strings[idx];
    }

    uint32_t getLength(uint32_t idx) const noexcept {
        // No lock needed - lengths array only grows, never shrinks
        if (idx >= lengths.size()) return 0;
        return lengths[idx];
    }
};

ISymbolMtxPool& pool() {
    static ISymbolMtxPool p;
    return p;
}

} // anonymous namespace

ISymbolMtx ISymbolMtx::intern(const char* str, size_t len) {
    return pool().intern(str, len);
}

ISymbolMtx ISymbolMtx::intern(const char* str) {
    return intern(str, str ? std::strlen(str) : 0);
}

const char* ISymbolMtx::c_str() const noexcept {
    return pool().getString(index_);
}

size_t ISymbolMtx::size() const noexcept {
    return pool().getLength(index_);
}

//bool ISymbolMtx::operator==(const char* s) const noexcept {
//    if (!s) return index_ == 0;
//    const char* mine = c_str();
//    return std::strcmp(mine, s) == 0;
//}

//bool ISymbolMtx::operator==(std::string_view sv) const noexcept {
//    size_t myLen = size();
//    if (myLen != sv.size()) return false;
//    return std::memcmp(c_str(), sv.data(), myLen) == 0;
//}
