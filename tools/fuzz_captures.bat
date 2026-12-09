@echo off
REM ===========================================================================
REM Capture-order fuzz harness.
REM
REM CaptureAnalyzer lays closure captures out in a deterministic (sorted) order,
REM so production codegen is reproducible. But the layout the allocator sees
REM still affects spill/colour decisions, and a latent miscompile may only fire
REM for SOME layouts. This sweeps the layout space deliberately: for each seed it
REM COLD-recompiles every module under PHORM_PERMUTE_CAPTURES (so prelude/thread
REM closures are re-fuzzed, not just fresh test closures) and runs the [exec]
REM suite under PHORM_VERIFY. A finding in a seed log is any of:
REM   - "FAILED:"  a wrong-result test (SEMANTIC miscompile the verifier misses)
REM   - "[VERIFY]" uninit-slot-read / invalid-reg-use / orphan-reload (static)
REM   - no "test cases:" completion line -> a crash (SIGSEGV abort)
REM
REM Per-seed logs land in trace\fuzz\seedN.log; analyse them afterward with grep.
REM
REM Usage:  tools\fuzz_captures.bat [N_SEEDS] [TAGS]
REM   N_SEEDS default 64, TAGS default [exec]
REM ===========================================================================
setlocal enabledelayedexpansion
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "PHORM_MODULES_PATH=%ROOT%\scripts/modules"
set "CONPHORM=%ROOT%\x64\Release\conphorm.exe"
set "N=%~1"
if "%N%"=="" set "N=64"
set "TAGS=%~2"
if "%TAGS%"=="" set "TAGS=[exec]"
set "OUT=%ROOT%\trace\fuzz"
if exist "%OUT%" rmdir /s /q "%OUT%"
mkdir "%OUT%"
set /a lastseed=%N%-1

echo fuzz_captures: seeds 0..%lastseed%  tags=%TAGS%  verify=on  cold-recompile
set "PHORM_VERIFY=1"
for /l %%s in (0,1,%lastseed%) do (
  del /q "%ROOT%\scripts\*.pmod" >nul 2>&1
  set "PHORM_PERMUTE_CAPTURES=%%s"
  "%CONPHORM%" "%TAGS%" > "%OUT%\seed%%s.log" 2>&1
  echo   seed %%s done
)
set "PHORM_VERIFY="
set "PHORM_PERMUTE_CAPTURES="

REM Restore the pinned (deterministic) pmods so the tree is left clean.
del /q "%ROOT%\scripts\*.pmod" >nul 2>&1
"%CONPHORM%" "[parallel]" >nul 2>&1
echo done. per-seed logs in %OUT% (grep for FAILED: / [VERIFY] / missing "test cases:")
endlocal
