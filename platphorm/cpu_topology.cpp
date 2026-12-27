#include <platphorm/cpu_topology.h>

#include <algorithm>
#include <thread>

#if defined(_WIN32)
#include <windows.h>

#include <cstddef>
#include <vector>
#elif defined(__linux__)
#include <sched.h>

#include <filesystem>
#include <fstream>
#include <string>
#endif

// Physical cores this process may run on, and how many of them have a level 3 cache; both 0 when
// the system does not say.
struct CoreCounts {
    int all = 0;
    int withL3 = 0;
};

#if defined(_WIN32)
static CoreCounts countCores() {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
    std::vector<std::byte> buffer(bytes);
    const auto info = [&](size_t at) {
        return reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
    };
    if (bytes == 0 || !GetLogicalProcessorInformationEx(RelationAll, info(0), &bytes)) return {};

    // A process in one processor group has a mask for it; one spanning several reads zero, and may
    // run anywhere.
    DWORD_PTR allowed = 0, system = 0;
    GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system);
    const auto mayRunOn = [&](const GROUP_AFFINITY& g) { return allowed == 0 || (g.Mask & allowed) != 0; };

    std::vector<GROUP_AFFINITY> l3;
    for (size_t at = 0; at < bytes; at += info(at)->Size)
        if (info(at)->Relationship == RelationCache && info(at)->Cache.Level == 3)
            l3.push_back(info(at)->Cache.GroupMask);

    CoreCounts n;
    for (size_t at = 0; at < bytes; at += info(at)->Size) {
        if (info(at)->Relationship != RelationProcessorCore) continue;
        const GROUP_AFFINITY& core = info(at)->Processor.GroupMask[0];
        if (!mayRunOn(core)) continue;
        ++n.all;
        if (std::any_of(l3.begin(), l3.end(), [&](const GROUP_AFFINITY& c) {
                return c.Group == core.Group && (c.Mask & core.Mask) != 0;
            }))
            ++n.withL3;
    }
    return n;
}
#elif defined(__linux__)
static CoreCounts countCores() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return {};
    CoreCounts n;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        // The core's hardware threads, as "8,24" or "8-9". It is counted at its first allowed one.
        std::ifstream siblings(dir + "/topology/thread_siblings_list");
        bool first = true;
        int from = 0;
        while (first && siblings >> from) {
            int to = from;
            if (siblings.peek() == '-') {
                siblings.get();
                siblings >> to;
            }
            for (int s = from; s <= to && s < cpu; ++s)
                if (CPU_ISSET(s, &allowed)) first = false;
            if (siblings.peek() == ',') siblings.get();
        }
        if (!first) continue;
        ++n.all;
        std::error_code none;
        if (std::filesystem::exists(dir + "/cache/index3", none)) ++n.withL3;
    }
    return n;
}
#else
static CoreCounts countCores() { return {}; }
#endif

int phorm_compute_core_count() {
    const CoreCounts n = countCores();
    if (n.withL3 > 0) return n.withL3;
    if (n.all > 0) return n.all;
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2);
}
