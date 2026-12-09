@echo off
rem Run every scripts\selftests\*_selftest.phorm module self-test across the config
rem matrix (interpreter / JIT  x  -O0 / -O2) and report pass/fail. A self-test's
rem main() returns its failure count (0 = pass); we also scan output for
rem [FAIL]/error: so a stale exit-0 test still gets caught. No external
rem dependency -- pure cmd, so it can run as a gate step to keep
rem the module self-tests (NOT covered by the conphorm C++ suite) from rotting.
rem
rem The matrix matters: a behavioral test keeps its interpreter/JIT + opt-on/off
rem spread rather than silently collapsing to a single config.
rem Optional first argument selects a SUBSET:
rem   (none) / all  every set
rem   core          *_selftest.phorm  -- the LANGUAGE: compiler + std modules
rem   ui            *_uitest.phorm    -- the UI framework, an APPLICATION
rem   numerics      *_numtest.phorm   -- the numerics library (blas, banded, eigen,
rem                                      iterative), a LIBRARY on the language
rem
rem THE LINE IS "language or application" -- not "is about the UI" (that describes
rem the subject matter, not the scope), and not "needs a window" (that conflates
rem EXERCISING the compiler with BEING compiler coverage; any large application
rem does the former, and it is still the application's gate that owns it).
rem
rem The UI framework is a CONSUMER of Phorm that happens to live in this repo. Its
rem tests answer "is the UI framework correct", which is a real question and not
rem this gate's. A compiler regression it would catch is one the compiler's own
rem tests should catch, and if they cannot, the gap is in those.
rem
rem The two sets are separate GLOBS, not a name filter, so the split lives in the
rem filename and a new test joins the right set by what it is called. That also
rem means a RENAME silently moves a test between gates -- check the glob counts
rem after renaming anything here.
rem
rem The gate defaults to `core` and takes --with-ui to run every set. It does NOT run
rem both by default.
setlocal enabledelayedexpansion
rem Optional %1 : which set to run -- core, ui, or all (default: all).
rem Optional %2 : the phorm.exe to exercise (default: the Release build).
rem The ASan gate passes its Release+ASan binary so the module self-tests get
rem sanitizer coverage. Without it the ASan gate never runs the .phorm module
rem runtime AT ALL -- the conphorm C++ suite does not exercise it -- so a
rem use-after-free inside a std module is invisible to the one gate whose whole
rem job is finding exactly that.
rem
rem Deliberately an ARGUMENT and not an environment variable : phorm.exe
rem hard-errors at startup on an unregistered PHORM_-prefixed var, and a
rem non-PHORM_ one would be a second, invisible convention for the same job.
rem The binary is %2 rather than %1 because the SET selector is the argument
rem every caller passes; the binary is the ASan gate's alone.
set "SELMODE=%~1"
if "%SELMODE%"=="" set "SELMODE=all"
if "%~2"=="" (set "PHORM=%~dp0..\x64\Release\phorm.exe") else (set "PHORM=%~f2")
rem Tag the trace files with the binary's configuration directory (Release,
rem Release+ASan, ...) so the ASan sweep does not overwrite the Release sweep's
rem evidence : the two gates run the SAME tests against DIFFERENT binaries, and
rem when one of them fails the first question is which.
for %%I in ("%PHORM%") do for %%J in ("%%~dpI.") do set "CFGTAG=%%~nxJ"
rem PUBLISH the chosen binary so a test that SPAWNS one can find it. This is not
rem a second way to select it -- %2 above is still the only selector -- it is the
rem selection being told to the children, which is the one thing an argument
rem cannot do. A test that spawns `phorm.exe` and guesses the path would exercise
rem a DIFFERENT binary from the one under test, and the ASan sweep is exactly the
rem case where that silently proves nothing.
rem
rem GATE_ rather than PHORM_ because phorm.exe hard-errors on an unregistered
rem PHORM_-prefixed variable, and because run_selftests.sh already names this
rem exact variable as its own input -- so the two runners agree rather than
rem inventing a second convention.
set "GATE_PHORM_BIN=%PHORM%"
set "PHORM_MODULES_PATH=%~dp0..\scripts\modules"
rem Read the allocator ledger at exit. PHORM_TRACK_ALLOCS is ON by default, so
rem every Phorm-heap alloc/free is recorded -- but phorm.exe only PRINTS the
rem ledger under PHORM_DUMP_ALLOCS. Without it a leak (one buffer per `s = a + b`,
rem say) passes every value assertion, because a leak still reads correctly. The
rem scan that consumes this lives in :run_cfg.
set "PHORM_DUMP_ALLOCS=1"
rem Accumulated self-test trace (in the repo trace dir, NOT %TEMP%): reset once here, then every
rem (test, config) run appends its output below. RUNOUTBASE names a PER-RUN scratch (the run index
rem is appended in :run_cfg) used only for the immediate [FAIL]/error scan. Repo-local too, NOT
rem %TEMP%: a %TEMP% path is shared across worktrees, so gating two checkouts at once would make
rem both fight over one scratch file and report bogus "cannot access the file" failures in BOTH
rem runs -- a false red, not a regression.
rem
rem PER-RUN rather than one reused name, because a test may legitimately leave a process holding
rem this file. process_selftest backgrounds `ping -n 11` on purpose, to prove run() returns at
rem child exit instead of waiting for pipe EOF; that orphan inherits phorm's stdout, which IS this
rem file, and holds it for ten seconds. With a reused name every later run's `>` would fail, and
rem the scan would report the PREVIOUS run's output; a per-run name cannot.
set "TMPOUT=%~dp0..\trace\phorm_selftest_%CFGTAG%.txt"
set "RUNOUTBASE=%~dp0..\trace\phorm_selftest_run_%CFGTAG%"
rem Per-test WALL times for the summary at the end. One line per test, written
rem with zero-padded centiseconds FIRST so a plain lexical `sort /R` orders it by
rem cost without needing a numeric sort cmd does not have.
set "WALLFILE=%~dp0..\trace\phorm_selftest_wall_%CFGTAG%.txt"
type nul > "%TMPOUT%"
type nul > "%WALLFILE%"
set /a TOTAL=0
set /a FAILED=0
rem WALL accounting in centiseconds.
rem
rem The `[ok]` line a test prints is its OWN testkit measurement -- the time
rem inside main() -- which EXCLUDES the compile that precedes it: summed over the
rem suite, ~7s of in-test time against a stage wall-clock of ~11 minutes.
rem
rem Split BY CONFIG because the two opt levels get separate pmods (opt-level
rem changes module output) while JIT on/off does not, so the first test at each
rem opt level pays for compiling std and the rest should not. Averaging the four
rem together hides exactly that.
set /a WALLALL=0
set /a WALL_I0=0
set /a WALL_I2=0
set /a WALL_J0=0
set /a WALL_J2=0
rem COMPILE timing, in TENTHS of a millisecond (the compiler prints one decimal;
rem tenths keep it exact in cmd's integer-only arithmetic).
rem
rem Sourced from the compiler's OWN instrument rather than inferred:
rem PHORM_COMPILE_TIMINGS makes each run print a `totals` block whose `Wall` is
rem the authoritative compile figure. Process-wall-minus-in-test would have folded
rem exe load, runtime init and teardown into "compile" and measured the wrong
rem thing.
rem
rem ONLY `Wall` is harvested. The same block carries `Sum exclusive` (on-thread
rem work) and `eff-parallelism`, and neither belongs in a per-STAGE total: summing
rem on-thread time over 460 runs and dividing by summed wall is a ratio of sums,
rem not an average parallelism, so it would answer no question while costing one
rem more findstr spawn per run -- in the stage whose cost IS spawning. Read
rem parallelism from a SINGLE run's own eff-parallelism line instead.
rem
rem RuntimeOnly, so it is NOT in the pmod fingerprint: turning it on cannot change
rem what gets compiled or invalidate a cached module.
set "PHORM_COMPILE_TIMINGS=1"
set /a CWALL=0
echo === Phorm module self-tests (interp/JIT x -O0/-O2) [%SELMODE%] ===
rem One flag per set, selected by exact name: with three sets a "not the other one"
rem test no longer identifies a single set. Separate single-line `set`s rather than
rem `&`-chained ones inside the parens: cmd.exe splits those by line boundary.
set "DO_CORE="
set "DO_UI="
set "DO_NUM="
if /I "%SELMODE%"=="all" set "DO_CORE=1"
if /I "%SELMODE%"=="all" set "DO_UI=1"
if /I "%SELMODE%"=="all" set "DO_NUM=1"
if /I "%SELMODE%"=="core" set "DO_CORE=1"
if /I "%SELMODE%"=="ui" set "DO_UI=1"
if /I "%SELMODE%"=="numerics" set "DO_NUM=1"
if defined DO_CORE (
    for %%S in ("%~dp0..\scripts\selftests\*_selftest.phorm") do (
        call :run_one "%%~fS" "%%~nxS"
    )
)
if defined DO_UI (
    for %%S in ("%~dp0..\scripts\selftests\*_uitest.phorm") do (
        call :run_one "%%~fS" "%%~nxS"
    )
)
if defined DO_NUM (
    for %%S in ("%~dp0..\scripts\selftests\*_numtest.phorm") do (
        call :run_one "%%~fS" "%%~nxS"
    )
)
echo.
rem --- WALL SUMMARY ---------------------------------------------------------
rem Printed to stdout so it lands in the GATE LOG (where the question "why is
rem this stage 11 minutes" actually gets asked) and appended to TMPOUT so the
rem per-config and per-test detail survives with the run's trace.
set /a "_D=WALLALL"
call :fmt_cs
echo Self-test wall: !_FMT!s total over !TOTAL! runs
set /a "_D=WALL_I0"
call :fmt_cs
set "_SI0=!_FMT!"
set /a "_D=WALL_I2"
call :fmt_cs
set "_SI2=!_FMT!"
set /a "_D=WALL_J0"
call :fmt_cs
set "_SJ0=!_FMT!"
set /a "_D=WALL_J2"
call :fmt_cs
echo   by config:  interp -O0 !_SI0!s   interp -O2 !_SI2!s   jit -O0 !_SJ0!s   jit -O2 !_FMT!s
rem COMPILE vs EVERYTHING ELSE. CWALL is the compiler's own compileAll wall summed
rem over every run, in TENTHS OF A MILLISECOND. The difference between the process
rem wall above and CWALL is what is spent OUTSIDE compiling: exe load, runtime
rem init, module-path setup, the allocator-ledger dump and teardown -- which on a
rem small test is about HALF the run, and is the part no amount of compiler work
rem will shorten.
rem
rem CWALL is converted with its OWN arithmetic rather than through :fmt_cs. The two
rem counters are in different units -- WALLALL in centiseconds from %TIME%, CWALL
rem in tenths of a ms from the compiler -- and feeding one to the other's formatter
rem would report the compile wall 10x too large. Per-run walls
rem run from tens to thousands of ms, so nothing here may assume a magnitude.
set /a "_CS_INT=CWALL/10000"
set /a "_CS_DEC=(CWALL/1000)%%10"
set /a "_D=WALLALL-(CWALL/100)"
call :fmt_cs
echo   compile:    compileAll wall !_CS_INT!.!_CS_DEC!s   outside-compile !_FMT!s
echo               ^(per-run compile parallelism is in each run's own
echo                eff-parallelism line; a ratio of SUMS is not an average^)
echo   slowest tests by wall (4 configs each):
rem `sort /R` on the zero-padded centisecond prefix. SHOWLEFT bounds the list --
rem without it every one of 115 tests prints and the summary stops being one.
set /a _SHOWLEFT=12
for /f "tokens=1,2" %%a in ('sort /R "%WALLFILE%" 2^>nul') do (
    if !_SHOWLEFT! GTR 0 (
        rem The `1` prefix defeats cmd's octal reading of a leading zero, so a
        rem 7-digit padded field becomes 10000000+value and the bias to remove is
        rem 10000000 -- NOT 1000000, which would report 4.14s as 90004.14s.
        set /a "_D=1%%a-10000000"
        call :fmt_cs
        echo     !_FMT!s  %%b
        set /a _SHOWLEFT-=1
    )
)
>>"%TMPOUT%" echo === wall summary: !WALLALL! cs total, i0=!WALL_I0! i2=!WALL_I2! j0=!WALL_J0! j2=!WALL_J2! ===
>>"%TMPOUT%" echo === compile summary: compileAll wall !CWALL! tenths-ms ===
echo.
echo Self-tests: !FAILED! failed of !TOTAL! runs
if !FAILED! GTR 0 exit /b 1
exit /b 0

rem --- run one self-test across all four configs; print one [ok] if all pass ---
:run_one
set "SCRIPT=%~1"
set "NAME=%~2"
set "NAME_STATUS=ok"
set "TK_REPORT="
set /a TESTWALL=0
call :run_cfg "interp -O0" ""  "-O0" "%SCRIPT%" "%NAME%"
call :run_cfg "interp -O2" ""  "-O2" "%SCRIPT%" "%NAME%"
call :run_cfg "jit -O0"    "1" "-O0" "%SCRIPT%" "%NAME%"
call :run_cfg "jit -O2"    "1" "-O2" "%SCRIPT%" "%NAME%"
rem Record this test's four-config wall for the summary, zero-padded to 7 digits
rem so `sort /R` puts the expensive ones first.
set "_P=0000000!TESTWALL!"
>>"%WALLFILE%" echo !_P:~-7! %NAME%
rem On success show the self-test's OWN report line (testkit's #on_exit prints
rem "[ok] <name> (<us> us, <n> checks)"); fall back to the file name for the few
rem tests that don't self-report.
rem The test's own report line PLUS the wall it actually cost. Both on one line
rem deliberately: the gap between them IS the compile-plus-spawn overhead, and
rem side by side nobody has to go and correlate two tables to see it.
set /a "_D=TESTWALL"
call :fmt_cs
if not "!NAME_STATUS!"=="ok" goto :eof
if defined TK_REPORT echo !TK_REPORT!  wall=!_FMT!s
if not defined TK_REPORT echo   [ok]   !NAME!  wall=!_FMT!s
goto :eof

rem --- %TIME% as centiseconds since midnight, into _CS ---------------------
rem The `1%%a-100` on every field is not decoration: cmd reads a leading zero as
rem OCTAL, so `08` is an invalid-number error. Prefixing 1 and subtracting 100 fixes
rem that. Comma is in the delims for locales that use it as the decimal separator.
rem
rem IT DOES NOT FIX THE SPACE-PADDED HOUR. Before 10:00 %TIME% reads " 9:44:10.39",
rem so the first token is " 9" and `1%%a` becomes `1 9` -- two terms -- and `set /a`
rem fails with "Unbalanced parenthesis", leaving the timer unset and every wall
rem printing 0.00s. The substitution below turns the space into a zero first. This
rem is invisible outside 00:00-09:59.
:now_cs
set "_T=%TIME: =0%"
for /f "tokens=1-4 delims=:.," %%a in ("!_T!") do (
    set /a "_CS=((1%%a-100)*3600 + (1%%b-100)*60 + (1%%c-100))*100 + (1%%d-100)"
)
goto :eof

rem --- centiseconds in !_D! as S.CC, into _FMT ------------------------------
:fmt_cs
set /a "_FS=_D/100"
set /a "_FR=_D%%100"
if !_FR! LSS 10 (set "_FMT=!_FS!.0!_FR!") else (set "_FMT=!_FS!.!_FR!")
goto :eof

rem --- run one (test, config); args: label jitflag optflag script name ---
:run_cfg
set /a TOTAL+=1
set "RUNOUT=%RUNOUTBASE%_!TOTAL!.txt"
if "%~2"=="1" ( set "PHORM_JIT=1" ) else ( set "PHORM_JIT=0" )
call :now_cs
set /a "_T0=_CS"
"%PHORM%" %~3 "%~4" > "%RUNOUT%" 2>&1
set "EXIT=!ERRORLEVEL!"
rem If the redirect itself failed there is no output to judge, and the scans below
rem would silently pass over an absent file (findstr finds no [FAIL], so the run
rem reads as clean). Report it as the harness failure it is instead of guessing.
if not exist "%RUNOUT%" (
    echo   [FAIL] %~5 ^(%~1 no output: could not create "%RUNOUT%"^)
    set /a FAILED+=1
    set "NAME_STATUS=fail"
    goto :eof
)
call :now_cs
set /a "_D=_CS-_T0"
rem Midnight rollover: a gate that straddles 00:00 would otherwise report a
rem negative duration and corrupt every total after it.
rem
rem BUT ONLY A *LARGE* NEGATIVE IS MIDNIGHT. A crossing yields _D near -8,640,000
rem centiseconds (24h less the run's own duration); a clock that steps backwards a
rem fraction of a second -- an NTP resync mid-sweep -- yields something like -54,
rem and adding 24h to THAT would report a 0.54s test as 86,399.46s.
rem
rem These totals are what a timing regression is judged against, so one poisoned
rem row makes the whole report unusable. A run cannot finish before it started, so
rem any small negative is noise and zero is the answer for it.
if !_D! LSS -1000000 set /a "_D+=8640000"
if !_D! LSS 0 set "_D=0"
set /a "WALLALL+=_D"
set /a "TESTWALL+=_D"
if "%~1"=="interp -O0" set /a "WALL_I0+=_D"
if "%~1"=="interp -O2" set /a "WALL_I2+=_D"
if "%~1"=="jit -O0"    set /a "WALL_J0+=_D"
if "%~1"=="jit -O2"    set /a "WALL_J2+=_D"
rem Harvest the compiler's own totals from this run, in tenths of a ms.
rem
rem `.` and space are BOTH delimiters, which splits "60.6" into two tokens and
rem reassembles it as 606 with no string slicing. The layout each line comes from:
rem     "    Wall                  60.6 ms"   -> tokens 2,3 = 60, 6
rem     "    Sum exclusive         91.1 ms"   -> tokens 3,4 = 91, 1  (two words)
rem Both depend on the compiler printing exactly ONE decimal place; a whole-number
rem form would shift `ms` into the fraction slot, so the regex requires the digit
rem and a changed format shows up as a zero total rather than as wrong arithmetic.
for /f "tokens=2,3 delims=. " %%a in ('findstr /R /C:"^    Wall  *[0-9][0-9]*\.[0-9]" "%RUNOUT%" 2^>nul') do set /a "CWALL+=%%a*10+%%b"
rem Per-(test,config) wall into the accumulated trace, so a single slow CONFIG of
rem one test is visible and not just its four-config total.
call :fmt_cs
>>"%TMPOUT%" echo === wall %~5 ^(%~1^) !_FMT!s ===
rem Append this run's output to the accumulated trace, headed by test + config + exit code.
>>"%TMPOUT%" echo === %~5 ^(%~1^) exit !EXIT! ===
type "%RUNOUT%" >> "%TMPOUT%"
rem Grab the self-test's own report line (testkit's #on_exit prints "[ok]/[FAIL] ...")
rem from the representative config, to show in place of the file name on success.
if "%~1"=="interp -O2" for /f "delims=" %%L in ('findstr /C:"[ok]" /C:"[FAIL]" "%RUNOUT%" 2^>nul') do set "TK_REPORT=%%L"
findstr /C:"[FAIL]" /C:"error:" "%RUNOUT%" >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    echo   [FAIL] %~5 ^(%~1^)
    type "%RUNOUT%"
    set /a FAILED+=1
    set "NAME_STATUS=fail"
) else if not "!EXIT!"=="0" (
    echo   [FAIL] %~5 ^(%~1 exit !EXIT!^)
    type "%RUNOUT%"
    set /a FAILED+=1
    set "NAME_STATUS=fail"
)
rem Leak gate. A clean run prints "[ALLOC] live=0 allocations"; anything else is
rem a Phorm-heap allocation that outlived __phorm_fini, i.e. a leak. Matched by
rem excluding the clean line rather than by a numeric pattern, so live=10 and
rem live=100 cannot slip past a "[1-9]" style test. Only reached when the run
rem itself succeeded: phorm.exe prints the ledger after main and __phorm_fini,
rem so a failing test has no ledger to judge.
findstr /C:"[ALLOC] live=" "%RUNOUT%" | findstr /V /C:"live=0 allocations" >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    for /f "delims=" %%L in ('findstr /C:"[ALLOC] live=" "%RUNOUT%" 2^>nul') do echo   [LEAK] %~5 ^(%~1^) %%L
    set /a FAILED+=1
    set "NAME_STATUS=fail"
)
rem Fold-in is done (TMPOUT has the full copy), so drop the per-run scratch rather
rem than leaving 488 of them behind. Best-effort on purpose: a test that left an
rem orphan holding this file cannot have it deleted yet, and that is not a failure
rem -- the file is already read and the next run uses a different name.
del "%RUNOUT%" >nul 2>&1
goto :eof
