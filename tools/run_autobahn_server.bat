@echo off
REM run_autobahn_server.bat — drive the Autobahn `fuzzingclient` mode
REM against our WebSocket *server* (scripts/ws_echo_server.phorm).
REM In this configuration autobahn drives the connection and we echo
REM frames back; the suite checks our framing/UTF-8/close/compression
REM compliance from the server side.
REM
REM Pair: tools/run_autobahn_client.bat drives the inverse role — our
REM client connects to a docker-hosted autobahn `fuzzingserver` and
REM runs through the same case set from the client side.
REM
REM Usage: run_autobahn_server.bat [--trace] [--dev]
REM   --trace  Enable per-actor runtime tracing (PHORM_ACTOR_TRACE=1)
REM            and delete any pre-existing trace\actor_trace*.log files
REM            so the new run's traces aren't mixed with stale ones.
REM            Output path: trace\actor_trace.<pid>.<tid>.log
REM
REM Prerequisites:
REM   - x64\Release\phorm.exe built (README, "Building")
REM   - Docker Desktop installed and running. Autobahn explicitly does
REM     NOT support Python 3 — `pip install autobahntestsuite` produces
REM     a wstest that fails on import (Python 2-era syntax). The
REM     project's own README points at the docker image as the
REM     supported path:
REM       crossbario/autobahn-testsuite (PyPy 2.7-based, frozen)
REM
REM What it does:
REM   1. Spawns scripts\ws_echo_server.phorm in the background bound to
REM      :9001 with PHORM_AUTO_SHUTDOWN_SEC=120 as a safety net.
REM   2. Waits up to 5s for the server to bind.
REM   3. Runs the docker image with this directory mounted, pointing
REM      `wstest -m fuzzingclient -s` at autobahn_fuzzingclient.json.
REM      Cases: 1.* (framing), 2.* (ping/pong), 3.*-4.* (opcodes / RSV
REM      bits), 5.* (fragmentation), 6.* (UTF-8), 7.* (close handshake),
REM      9.* (limits), 10.* (misc), 12.*/13.* (permessage-deflate).
REM   4. Server self-shuts via PHORM_AUTO_SHUTDOWN_SEC — bat returns
REM      as soon as the docker run finishes.
REM   5. Prints the location of the HTML report.
REM
REM Not in any default CI loop — runs by hand. Output:
REM   trace\autobahn-report\index.html   (the headline report)
REM   trace\autobahn-server.log          (server stdout/stderr)
REM   trace\autobahn-wstest.log          (docker stdout/stderr)

setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set TRACE=%ROOT%\trace

REM Parse args. Anything other than --trace / --dev is a hard error
REM rather than silently ignored.
set ENABLE_TRACE=0
set USE_DEV_EXE=0
:argloop
if "%~1"=="" goto argdone
if /I "%~1"=="--trace" (
    set ENABLE_TRACE=1
    shift
    goto argloop
)
if /I "%~1"=="--dev" (
    set USE_DEV_EXE=1
    shift
    goto argloop
)
echo ERROR: unknown argument '%~1'. Supported: --trace --dev
endlocal
exit /b 2
:argdone
set SERVER_SCRIPT=%ROOT%\scripts\ws_echo_server.phorm
set SPEC=%ROOT%\tools\autobahn_fuzzingclient.json
set SERVER_LOG=%TRACE%\autobahn-server.log
set WSTEST_LOG=%TRACE%\autobahn-wstest.log
set REPORT_DIR=%TRACE%\autobahn-report

REM Default: use the master snapshot rather than the working-tree binary
REM so autobahn results aren't sensitive to in-progress compiler edits.
REM Refresh via `cp x64/Release/phorm.exe x64/Release/phorm_master.exe`
REM after every commit.
REM
REM --dev: use the working-tree phorm.exe instead. For one-off
REM diagnostic runs that need uncommitted instrumentation (extra
REM tracing, env-gated dumps) without disturbing the master snapshot.
if "%USE_DEV_EXE%"=="1" (
    set PHORM_EXE=%ROOT%\x64\Release\phorm.exe
    echo Using --dev exe: %PHORM_EXE%
) else (
    set PHORM_EXE=%ROOT%\x64\Release\phorm_master.exe
)
if not exist "%PHORM_EXE%" (
    echo ERROR: %PHORM_EXE% not found.
    if "%USE_DEV_EXE%"=="1" (
        echo Build it first ^(README, "Building"^) and retry.
    ) else (
        echo Build + copy phorm.exe to phorm_master.exe.
    )
    endlocal
    exit /b 1
)

REM Docker Desktop adds its bin to PATH for new shells, but anything
REM launched from a session that predates the install won't have it.
REM Prepend the canonical install path so the bat works in either case.
set PATH=C:\Program Files\Docker\Docker\resources\bin;%PATH%
where docker >nul 2>&1
if errorlevel 1 (
    echo ERROR: docker not on PATH. Install Docker Desktop ^(Autobahn's
    echo official setup; pip install autobahntestsuite is broken on Python 3^).
    endlocal
    exit /b 1
)

if not exist "%TRACE%" mkdir "%TRACE%"
if exist "%REPORT_DIR%" rmdir /s /q "%REPORT_DIR%" >nul 2>&1
mkdir "%REPORT_DIR%"

REM Server's hard ceiling. The full 1.*-10.* case set is 301 tests
REM and can run several minutes (especially 9.* with 1-16 MB payloads
REM and 6.22.* with thousands of UTF-8 boundary cases). 600s is the
REM safety cap if wstest itself wedges; on a healthy run the docker
REM container exits naturally and the bat moves on without waiting.
set PHORM_MODULES_PATH=%ROOT%\scripts/modules
set PHORM_AUTO_SHUTDOWN_SEC=600
REM JIT is the only configuration that gives the byte-level hot paths
REM (_ws_unmask, utf8_feed, parser per-fragment work) native-code
REM throughput. Without it the interpreter dominates frame-processing
REM cost and the 9.5.* fragmented cases run 10-100x slower than they
REM should — Autobahn cases time out on the 100s per-case budget.
set PHORM_JIT=1
if "%ENABLE_TRACE%"=="1" (
    set PHORM_ACTOR_TRACE=1
    REM Wipe any prior trace files so this run's traces aren't
    REM polluted with leftovers from a previous bat invocation.
    del /q "%TRACE%\actor_trace*.log" >nul 2>&1
    echo Actor tracing enabled, prior trace\actor_trace*.log cleared.
)

echo Starting Phorm WS echo server...
start /b "" cmd /c ""%PHORM_EXE%" "%SERVER_SCRIPT%" > "%SERVER_LOG%" 2>&1"

REM Wait for the server to bind. We probe by tail-grepping for the
REM "listening on" line; if it doesn't show up in 5s, abort.
set SERVER_READY=0
for /l %%i in (1,1,50) do (
    if "%SERVER_READY%"=="0" (
        findstr /c:"listening on ws://127.0.0.1:9001/" "%SERVER_LOG%" >nul 2>&1
        if not errorlevel 1 set SERVER_READY=1
        if "%SERVER_READY%"=="0" (
            powershell -NoProfile -Command "Start-Sleep -Milliseconds 100" >nul
        )
    )
)
if "%SERVER_READY%"=="0" (
    echo ERROR: server did not bind within 5s. See %SERVER_LOG%.
    endlocal
    exit /b 1
)
echo Server bound to ws://127.0.0.1:9001/ — running fuzzingclient via docker...

REM Bind-mount the spec at /spec.json and the report dir at /reports
REM (the spec's `outdir` is /reports). host.docker.internal is the
REM Docker Desktop convention for "the host gateway" — that's how the
REM containerised wstest reaches our :9001 echo server. --rm cleans
REM up the container after the run.
REM
REM We also mount tools/case12_x_x.py over the in-image copy so every
REM 12.* per-case WAITSECS becomes the value of
REM PHORM_AUTOBAHN_CASE_TIMEOUT (default 30s in the patched copy).
REM The in-image defaults are 60-480s, sized for testing across actual
REM networks; on localhost 30s is well over enough to round-trip 1000
REM messages of any sensible payload while still failing fast on a
REM real hang. Override at run time:
REM     set PHORM_AUTOBAHN_CASE_TIMEOUT=10  (smoke loop)
REM     set PHORM_AUTOBAHN_CASE_TIMEOUT=120 (perf chase)
REM
REM Also bind-mount tools/fuzzing.py over the in-image copy. Upstream
REM autobahn buffers all per-case results in memory and only writes
REM them to disk in createReports() when the whole suite finishes;
REM if the run hangs or is killed mid-suite, no reports survive. The
REM patched copy calls createAgentCaseReportJSON() inside logCase()
REM so each per-case .json appears as soon as its case completes —
REM you can watch progress with `ls trace/autobahn-report | wc -l`
REM and a kill mid-run still leaves partial results.
set CASE12_PATCH=%ROOT%\tools\case12_x_x.py
set FUZZING_PATCH=%ROOT%\tools\fuzzing.py
if not defined PHORM_AUTOBAHN_CASE_TIMEOUT set PHORM_AUTOBAHN_CASE_TIMEOUT=30
docker run --rm ^
    -e PHORM_AUTOBAHN_CASE_TIMEOUT=%PHORM_AUTOBAHN_CASE_TIMEOUT% ^
    -v "%SPEC%:/spec.json" ^
    -v "%REPORT_DIR%:/reports" ^
    -v "%CASE12_PATCH%:/opt/pypy/site-packages/autobahntestsuite/case/case12_x_x.py" ^
    -v "%FUZZING_PATCH%:/opt/pypy/site-packages/autobahntestsuite/fuzzing.py" ^
    crossbario/autobahn-testsuite ^
    wstest -m fuzzingclient -s /spec.json > "%WSTEST_LOG%" 2>&1
set WSTEST_RC=%ERRORLEVEL%

echo.
echo --- Autobahn fuzzingclient finished (rc=%WSTEST_RC%) ---
echo Report:        %REPORT_DIR%\index.html
echo Server log:    %SERVER_LOG%
echo Wstest log:    %WSTEST_LOG%

REM Hit the /quit endpoint so the server's acceptor loop releases and
REM the spawned cmd's pipe handles close — without this PowerShell (and
REM other shells that wait on the full process tree) hang after the
REM bat exits, even though wstest is done. PHORM_AUTO_SHUTDOWN_SEC is
REM still the safety net; this is the cooperative fast path.
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri http://127.0.0.1:9001/quit -UseBasicParsing -TimeoutSec 5 | Out-Null } catch {}" >nul 2>&1

endlocal & exit /b %WSTEST_RC%
