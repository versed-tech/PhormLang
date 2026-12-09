#include <transphorm/file_holders.h>

#ifdef _WIN32
#include <windows.h>
#include <restartmanager.h>
#pragma comment(lib, "rstrtmgr.lib")

#include <vector>

std::string describeFileHolders(const std::string& path) {
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return "";
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);

    DWORD session = 0;
    WCHAR key[CCH_RM_SESSION_KEY + 1] = {};
    if (RmStartSession(&session, 0, key) != ERROR_SUCCESS) return "";
    std::string out;
    LPCWSTR files[] = {wpath.c_str()};
    if (RmRegisterResources(session, 1, files, 0, nullptr, 0, nullptr) == ERROR_SUCCESS) {
        UINT needed = 0, count = 0;
        DWORD reasons = 0;
        DWORD rc = RmGetList(session, &needed, &count, nullptr, &reasons);
        std::vector<RM_PROCESS_INFO> infos;
        if (rc == ERROR_MORE_DATA && needed > 0) {
            infos.resize(needed);
            count = needed;
            rc = RmGetList(session, &needed, &count, infos.data(), &reasons);
        }
        if (rc == ERROR_SUCCESS) {
            for (UINT i = 0; i < count; ++i) {
                const RM_PROCESS_INFO& p = infos[i];
                const int n = WideCharToMultiByte(CP_UTF8, 0, p.strAppName, -1, nullptr, 0,
                                                  nullptr, nullptr);
                std::string name(n > 0 ? static_cast<size_t>(n - 1) : 0, '\0');
                if (n > 1)
                    WideCharToMultiByte(CP_UTF8, 0, p.strAppName, -1, name.data(), n,
                                        nullptr, nullptr);
                out += out.empty() ? "held by " : ", ";
                out += (name.empty() ? std::string("?") : name) + " (pid " +
                       std::to_string(p.Process.dwProcessId) +
                       (p.Process.dwProcessId == GetCurrentProcessId() ? ", THIS process" : "") +
                       ")";
            }
        }
    }
    RmEndSession(session);
    return out;
}

#else

std::string describeFileHolders(const std::string& /*path*/) { return ""; }

#endif
