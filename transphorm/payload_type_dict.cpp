#include <transphorm/payload_type_dict.h>

#include <transphorm/compile_timing.h>   // Probe: lock wait and fill time

#include <stdexcept>
#include <string>

static uint64_t dictKey(ISymbol name, ISymbol module) {
    return (static_cast<uint64_t>(name.index()) << 32) | module.index();
}

PayloadTypeDict& PayloadTypeDict::session() {
    static PayloadTypeDict dict;
    return dict;
}

PayloadTypeDict::~PayloadTypeDict() {
    for (auto& c : chunks_) delete[] c.load(std::memory_order_relaxed);
}

PayloadTypeDict::Entry& PayloadTypeDict::slot(uint32_t id) const {
    Entry* chunk = chunks_[id >> kChunkBits].load(std::memory_order_acquire);
    return chunk[id & (kChunk - 1)];
}

uint32_t PayloadTypeDict::intern(ISymbol name, ISymbol module,
                                 const std::function<void(Entry&)>& fill, bool& filledHere) {
    // Lock probes time the ACQUISITION only, so their ns is wait; `dict.fill` is the fill lock's hold.
    static compile_timing::Probe probeReadWait("dict.indexReadLock(wait)");
    static compile_timing::Probe probeFillWait("dict.fillLock(wait)");
    static compile_timing::Probe probeWriteWait("dict.indexWriteLock(wait)");
    static compile_timing::Probe probeFill("dict.fill(inclusive)");
    filledHere = false;
    const uint64_t key = dictKey(name, module);
    {
        std::shared_lock<std::shared_mutex> lk(indexMutex_, std::defer_lock);
        {
            compile_timing::ProbeScope scope(probeReadWait);
            lk.lock();
        }
        auto it = index_.find(key);
        if (it != index_.end() && slot(it->second).complete.load(std::memory_order_acquire))
            return it->second;
    }
    std::unique_lock<std::recursive_mutex> fillLk(fillMutex_, std::defer_lock);
    {
        compile_timing::ProbeScope scope(probeFillWait);
        fillLk.lock();
    }
    uint32_t id;
    {
        std::unique_lock<std::shared_mutex> lk(indexMutex_, std::defer_lock);
        {
            compile_timing::ProbeScope scope(probeWriteWait);
            lk.lock();
        }
        auto [it, inserted] = index_.try_emplace(key, count_);
        if (!inserted) {
            // Under fillMutex_ an incomplete entry can only be one this thread is filling
            // (a cycle). With no fill in progress it is one whose fill threw.
            if (fillDepth_ == 0 && !slot(it->second).complete.load(std::memory_order_acquire))
                throw std::runtime_error(std::string("PayloadTypeDict: type '") + name.c_str()
                    + "' (module '" + module.c_str() + "') was interned by a fill that failed");
            return it->second;
        }
        id = count_++;
        if (id >= kChunk * kMaxChunks)
            throw std::runtime_error("PayloadTypeDict: more than " + std::to_string(kChunk * kMaxChunks)
                + " distinct payload types in one session");
        auto& chunk = chunks_[id >> kChunkBits];
        if (!chunk.load(std::memory_order_relaxed))
            chunk.store(new Entry[kChunk], std::memory_order_release);
    }
    Entry& e = slot(id);
    ++fillDepth_;
    try {
        compile_timing::ProbeScope scope(probeFill);
        fill(e);
    } catch (...) {
        --fillDepth_;
        throw;
    }
    --fillDepth_;
    e.complete.store(true, std::memory_order_release);
    filledHere = true;
    return id;
}

const PayloadTypeDict::Entry& PayloadTypeDict::at(uint32_t id) const {
    if (id >= kChunk * kMaxChunks || !chunks_[id >> kChunkBits].load(std::memory_order_acquire))
        throw std::runtime_error("PayloadTypeDict: type id " + std::to_string(id) + " was never interned");
    const Entry& e = slot(id);
    if (!e.complete.load(std::memory_order_acquire))
        throw std::runtime_error("PayloadTypeDict: type id " + std::to_string(id)
            + " is referenced before its entry was completed");
    return e;
}

const PayloadTypeDict::Entry* PayloadTypeDict::completed(uint32_t id) const {
    if (id >= kChunk * kMaxChunks || !chunks_[id >> kChunkBits].load(std::memory_order_acquire))
        throw std::runtime_error("PayloadTypeDict: type id " + std::to_string(id) + " was never interned");
    const Entry& e = slot(id);
    return e.complete.load(std::memory_order_acquire) ? &e : nullptr;
}

void PayloadTypeDict::mergeFlags(uint32_t id, uint64_t flags) {
    slot(id).flags.fetch_or(flags, std::memory_order_relaxed);
}

void PayloadTypeDict::clear() {
    std::lock_guard<std::recursive_mutex> fillLk(fillMutex_);
    std::unique_lock<std::shared_mutex> lk(indexMutex_);
    for (auto& c : chunks_) {
        delete[] c.load(std::memory_order_relaxed);
        c.store(nullptr, std::memory_order_relaxed);
    }
    index_.clear();
    count_ = 0;
    generation_.fetch_add(1, std::memory_order_acq_rel);
}
