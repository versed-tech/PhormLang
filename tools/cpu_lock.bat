@echo off
REM cpu_lock.bat acquire "<run>" [pinned] | release -- tools\cpu_lock.ps1 for the build bats.
REM
REM Must be CALLed (`call cpu_lock.bat ...`), never run in a child cmd: the lock's owner
REM is the cmd process that called the script, and a CALL keeps that the build bat's
REM own process, so the lock lives exactly as long as the build does.
REM
REM acquire blocks until an unpinned slot is free, or with `pinned` until the machine is this
REM run's alone (printing who it waits for), and exits non-zero only if the lock could not be
REM taken at all. A lock is not upgraded: release the unpinned slot before asking for the
REM pinned one.
if /i "%~1"=="release" goto release
if /i not "%~1"=="acquire" (
    echo cpu_lock.bat: usage: cpu_lock.bat acquire "<run>" [pinned] ^| release
    exit /b 2
)
set "CPU_LOCK_KIND=unpinned"
if /i "%~3"=="pinned" set "CPU_LOCK_KIND=pinned"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0cpu_lock.ps1" -Acquire %CPU_LOCK_KIND% -What "%~2"
exit /b %ERRORLEVEL%
:release
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0cpu_lock.ps1" -Release
exit /b %ERRORLEVEL%
