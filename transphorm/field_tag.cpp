#include <transphorm/field_tag.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

static constexpr uint32_t kWidthBits = 3;
static constexpr uint32_t kWidthMask = (1u << kWidthBits) - 1;
static constexpr uint32_t kFieldBits = 11;
static constexpr uint32_t kFieldMask = (1u << kFieldBits) - 1;
static constexpr uint32_t kMaxSteps = 6;   // a deeper path keeps its innermost ones

// Outermost first.
struct FieldPath {
    uint32_t count = 0;
    uint32_t steps[kMaxSteps] = {};
    bool operator==(const FieldPath& o) const {
        return count == o.count && std::equal(steps, steps + count, o.steps);
    }
};

struct FieldPathHash {
    size_t operator()(const FieldPath& p) const {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < p.count; ++i) h = (h ^ p.steps[i]) * 1099511628211ull;
        return static_cast<size_t>(h ^ (h >> 32));
    }
};

// Every path of the process, by number from 1. A path never moves and is never changed, so a
// reader takes no lock: whoever hands it a tag has handed over the path with it.
static constexpr uint32_t kChunkPaths = 1024;
static constexpr uint32_t kChunks = 4096;
static std::atomic<FieldPath*> g_pathChunks[kChunks];
static std::mutex g_pathMutex;             // guards the map, and adding a path

static const FieldPath& pathOf(uint32_t tag) {
    const uint32_t n = tag >> kWidthBits;
    return g_pathChunks[n / kChunkPaths].load(std::memory_order_acquire)[n % kChunkPaths];
}

// The path's tag with no width. 0 once the table is full: unknown.
static uint32_t tagOfPath(const FieldPath& path) {
    static std::unordered_map<FieldPath, uint32_t, FieldPathHash> numbers;
    std::lock_guard<std::mutex> lock(g_pathMutex);
    const auto known = numbers.find(path);
    if (known != numbers.end()) return known->second << kWidthBits;
    const uint32_t n = static_cast<uint32_t>(numbers.size()) + 1;
    if (n >= kChunks * kChunkPaths) return 0;
    std::atomic<FieldPath*>& chunk = g_pathChunks[n / kChunkPaths];
    if (!chunk.load(std::memory_order_relaxed))
        chunk.store(std::make_unique<FieldPath[]>(kChunkPaths).release(), std::memory_order_release);
    chunk.load(std::memory_order_relaxed)[n % kChunkPaths] = path;
    numbers.emplace(path, n);
    return n << kWidthBits;
}

static uint32_t hashText(uint32_t h, const char* text) {   // FNV-1a
    for (const char* c = text; *c; ++c) h = (h ^ static_cast<unsigned char>(*c)) * 16777619u;
    return h;
}

static bool sameStruct(uint32_t stepA, uint32_t stepB) { return (stepA >> kFieldBits) == (stepB >> kFieldBits); }

uint32_t makeFieldTag(uint32_t outer, const char* module, const char* name, size_t field) {
    if (field + 1 > kFieldMask) return 0;
    uint32_t h = hashText(hashText(hashText(2166136261u, module), "."), name);
    h ^= h >> 21;               // the high bits into the ones kept
    const uint32_t step = (h << kFieldBits) | static_cast<uint32_t>(field + 1);
    FieldPath path;
    if (outer != 0) {
        const FieldPath& from = pathOf(outer);
        uint32_t first = from.count == kMaxSteps ? 1 : 0;
        for (uint32_t i = 0; i < from.count; ++i)
            if (sameStruct(from.steps[i], step)) first = i + 1;
        for (uint32_t i = first; i < from.count; ++i) path.steps[path.count++] = from.steps[i];
    }
    path.steps[path.count++] = step;
    return tagOfPath(path);
}

uint32_t fieldTagOfWidth(uint32_t tag, size_t bytes) {
    if (tag == 0) return 0;
    for (uint32_t w = 0; w <= 6; ++w)
        if (bytes == (size_t{1} << w)) return (tag & ~kWidthMask) | w;
    return 0;
}

size_t fieldTagBytes(uint32_t tag) {
    return tag == 0 ? 0 : size_t{1} << (tag & kWidthMask);
}

bool differentFieldsOfOneStruct(uint32_t a, uint32_t b, bool innermostOnly) {
    if (a == 0 || b == 0 || (a >> kWidthBits) == (b >> kWidthBits)) return false;
    const FieldPath& pa = pathOf(a);
    const FieldPath& pb = pathOf(b);
    for (uint32_t i = innermostOnly ? pa.count - 1 : 0; i < pa.count; ++i)
        for (uint32_t j = innermostOnly ? pb.count - 1 : 0; j < pb.count; ++j)
            if (sameStruct(pa.steps[i], pb.steps[j]) && pa.steps[i] != pb.steps[j]) return true;
    return false;
}

std::string describeFieldTag(uint32_t tag) {
    std::string out;
    const FieldPath& path = pathOf(tag);
    for (uint32_t i = 0; i < path.count; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%s%x.%u", i ? "/" : "", path.steps[i] >> kFieldBits,
                      (path.steps[i] & kFieldMask) - 1);
        out += buf;
    }
    return out;
}

// The first byte: the number of steps, and the width above it.
void writeFieldTag(std::vector<uint8_t>& out, uint32_t tag) {
    if (tag == 0) { out.push_back(0); return; }
    const FieldPath& path = pathOf(tag);
    out.push_back(static_cast<uint8_t>(path.count << kWidthBits | (tag & kWidthMask)));
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(path.steps);
    out.insert(out.end(), bytes, bytes + path.count * sizeof(uint32_t));
}

uint32_t readFieldTag(const uint8_t* data, size_t& offset, size_t dataSize) {
    if (offset >= dataSize) throw std::runtime_error("field tag: unexpected end of data");
    const uint8_t head = data[offset++];
    if (head == 0) return 0;
    FieldPath path;
    path.count = head >> kWidthBits;
    if (path.count == 0 || path.count > kMaxSteps) throw std::runtime_error("field tag: no such number of steps");
    const size_t bytes = path.count * sizeof(uint32_t);
    if (offset + bytes > dataSize) throw std::runtime_error("field tag: unexpected end of data");
    std::memcpy(path.steps, data + offset, bytes);
    offset += bytes;
    const uint32_t tag = tagOfPath(path);
    return tag == 0 ? 0 : tag | (head & kWidthMask);
}
