@echo off
REM check_tracking.bat <config> -- before a build, delete every object whose MSBuild tracker
REM record lacks a header its source includes (include_dag.phorm --check-tracking: why).
REM
REM MSBuild recompiles an object only when a file in its record changed, so an object whose
REM record was cut short (2026-12-03: by builds that failed on broken headers) is never rebuilt
REM after a header edit, and keeps that header's old layout. Deleting it makes the build that
REM follows compile it and write a whole record. A program whose link records a stopped build
REM left empty is the same case: MSBuild would never link it again, so they are deleted.
REM
REM It runs on the phorm.exe of the last Release build, or of <config>'s; with neither (a fresh
REM tree, which has no objects to check) it says so and does nothing. A failure of the check is
REM reported and does not stop the build: the build itself is still the way to get a working
REM phorm.exe, and the objects' layout check (#pragma detect_mismatch) still stands behind it.
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
if "%~1"=="" (
    echo check_tracking: usage: check_tracking.bat ^<config^>
    endlocal & exit /b 2
)
set "EXE=%ROOT%\x64\Release\phorm.exe"
if not exist "%EXE%" set "EXE=%ROOT%\x64\%~1\phorm.exe"
if not exist "%EXE%" (
    echo check_tracking: no phorm.exe yet, nothing to check
    endlocal & exit /b 0
)
set "PHORM_MODULES_PATH=%ROOT%\scripts\modules"
pushd "%ROOT%"
"%EXE%" -O2 --flag jit=1 "%ROOT%\tools\include_dag.phorm" --check-tracking "%~1" --apply
if errorlevel 1 echo check_tracking: WARNING -- the check failed; the build goes ahead without it
popd
endlocal & exit /b 0
