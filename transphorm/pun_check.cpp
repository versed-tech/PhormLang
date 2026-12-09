#include <transphorm/pun_check.h>

#include <transphorm/op_registry.h>   // renderInstr

#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

// Per-byte class of the last tagged store: 1 = integer/pointer, 2 = float. A byte
// with no entry has no known type (never stored by a tagged access, or freshly
// allocated), and is never reported.
static std::mutex g_punMutex;
static std::unordered_map<uintptr_t, uint8_t> g_punShadow;

void punCheckClear(uintptr_t addr, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_punMutex);
    for (size_t i = 0; i < bytes; ++i) g_punShadow.erase(addr + i);
}

void punCheckAccess(const Instruction& in, uintptr_t addr, size_t bytes, bool isFp,
                    bool isStore, const char* fn) {
    const uint8_t cls = isFp ? 2 : 1;
    std::lock_guard<std::mutex> lock(g_punMutex);
    if (isStore) {
        for (size_t i = 0; i < bytes; ++i) g_punShadow[addr + i] = cls;
        return;
    }
    for (size_t i = 0; i < bytes; ++i) {
        auto it = g_punShadow.find(addr + i);
        if (it == g_punShadow.end() || it->second == cls) continue;
        // Loud: a checker that only printed would leave a gate green with a pun in it.
        char where[32];
        std::snprintf(where, sizeof where, "%p", reinterpret_cast<void*>(addr));
        throw std::runtime_error(std::string("pun: ") + (fn ? fn : "?") + ": `" + renderInstr(in) +
                                 "` reads " + (isFp ? "a float" : "an integer/pointer") +
                                 " from bytes last stored as " +
                                 (isFp ? "an integer/pointer" : "a float") + " (addr " + where + ")");
    }
}
