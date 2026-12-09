// A thread another component starts in the process before the C runtime has initialized (a
// profiler's injection thread: Nsight Compute creates one when it starts phorm) runs every
// dynamically initialized thread_local's constructor through the TLS callback, with the CRT
// heap not yet set up. A namespace-scope thread_local whose constructor allocates then calls
// malloc on a null heap, and the process dies before main. The test starts this binary
// suspended, creates such a thread in it (kernel32's Sleep(0), as an injector's loader thread
// would run), lets the process go and requires its normal exit.
#if defined(_WIN32)
#include <transphorm/executable_path.h>

#include <conphorm/catch.hpp>

#include <windows.h>
#include <string>

TEST_CASE("a thread started in the process before the C runtime does not crash it", "[startup]") {
    const std::wstring exe = executablePath().wstring();
    std::wstring cmd = L"\"" + exe + L"\" --help";
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE nul = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    REQUIRE(nul != INVALID_HANDLE_VALUE);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = nul;
    si.hStdError = nul;
    PROCESS_INFORMATION pi{};
    REQUIRE(CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr, nullptr, &si,
                           &pi));
    // kernel32 sits at the same address in every process of a boot, so this process's Sleep is
    // the child's. Through void (*)(), the generic function pointer: Sleep is not a thread routine,
    // and gcc refuses the direct cast between the two function types.
    auto sleep = reinterpret_cast<LPTHREAD_START_ROUTINE>(
        reinterpret_cast<void (*)()>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "Sleep")));
    HANDLE early = CreateRemoteThread(pi.hProcess, nullptr, 0, sleep, nullptr, 0, nullptr);
    REQUIRE(early != nullptr);
    CHECK(WaitForSingleObject(early, 10000) == WAIT_OBJECT_0);
    ResumeThread(pi.hThread);
    const DWORD waited = WaitForSingleObject(pi.hProcess, 60000);
    if (waited != WAIT_OBJECT_0) { TerminateProcess(pi.hProcess, 1); }
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(early);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(nul);
    REQUIRE(waited == WAIT_OBJECT_0);
    INFO("exit code 0x" << std::hex << code);
    REQUIRE(code == 0);
}
#endif
