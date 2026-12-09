@echo off
REM cpu_lock.bat acquire "<run>" | release -- tools\cpu_lock.ps1 for the build bats.
REM
REM Must be CALLed (`call cpu_lock.bat ...`), never run in a child cmd: the lock's owner
REM is the cmd process that called the script, and a CALL keeps that the build bat's
REM own process, so the lock lives exactly as long as the build does.
REM
REM acquire blocks until an unpinned slot is free (printing who it waits for) and
REM exits non-zero only if the lock could not be taken at all.
if /i "%~1"=="release" goto release
if /i not "%~1"=="acquire" (
    echo cpu_lock.bat: usage: cpu_lock.bat acquire "<run>" ^| release
    exit /b 2
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0cpu_lock.ps1" -Acquire unpinned -What "%~2"
exit /b %ERRORLEVEL%
:release
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0cpu_lock.ps1" -Release
exit /b %ERRORLEVEL%
