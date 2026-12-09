@echo off
REM run_autobahn_client.bat — drive the Autobahn `fuzzingserver` mode
REM against our WebSocket *client* (scripts/autobahn_client.phorm).
REM In this configuration docker hosts the WS server and our client
REM walks the case list, echoing every received frame back; the suite
REM checks our framing/UTF-8/close/compression compliance from the
REM client side.
REM
REM Pair: tools/run_autobahn_server.bat drives the inverse role —
REM autobahn acts as fuzzingclient against our echo server.
REM
REM Usage: run_autobahn_client.bat [--dev]
REM   --dev    Use the working-tree x64\Release\phorm.exe instead of
REM            the master snapshot. For one-off diagnostic runs
REM            against uncommitted compiler edits.
REM
REM Prerequisites:
REM   - x64\Release\phorm_master.exe (or --dev → phorm.exe) built.
REM   - Docker Desktop running. crossbario/autobahn-testsuite image
REM     (PyPy 2.7-based, frozen) — same image as the server bat.
REM
REM What it does:
REM   1. Starts the docker autobahn fuzzingserver detached, with
REM      autobahn_fuzzingserver.json mounted at /spec.json. Bound to
REM      :9001 on the host.
REM   2. Waits up to 5s for the server to bind.
REM   3. Runs scripts\autobahn_client.phorm — connects to
REM      /getCaseCount, then to /runCase?case=N&agent=phorm for each
REM      case 1..N (echoing every frame back), then /updateReports.
REM   4. Stops the docker container.
REM
REM Output:
REM   trace\autobahn-report\index.html  — headline report (mounted dir)
REM   trace\autobahn-server-fs.log      — docker fuzzingserver stdout
REM   trace\autobahn-client.log         — our Phorm client stdout

setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set TRACE=%ROOT%\trace

REM Parse args.
set USE_DEV_EXE=0
:argloop
if "%~1"=="" goto argdone
if /I "%~1"=="--dev" (
    set USE_DEV_EXE=1
    shift
    goto argloop
)
echo ERROR: unknown argument '%~1'. Supported: --dev
endlocal
exit /b 2
:argdone

set CLIENT_SCRIPT=%ROOT%\scripts\autobahn_client.phorm
set SPEC=%ROOT%\tools\autobahn_fuzzingserver.json
set SERVER_LOG=%TRACE%\autobahn-server-fs.log
set CLIENT_LOG=%TRACE%\autobahn-client.log
set REPORT_DIR=%TRACE%\autobahn-report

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

REM Docker on PATH — same handling as the server bat.
set PATH=C:\Program Files\Docker\Docker\resources\bin;%PATH%
where docker >nul 2>&1
if errorlevel 1 (
    echo ERROR: docker not on PATH. Install Docker Desktop.
    endlocal
    exit /b 1
)

if not exist "%TRACE%" mkdir "%TRACE%"
if exist "%REPORT_DIR%" rmdir /s /q "%REPORT_DIR%" >nul 2>&1
mkdir "%REPORT_DIR%"

REM Best-effort: tear down a stale `autobahn_fs` container left over
REM from a killed prior run, so `--name autobahn_fs` below doesn't
REM error with a name conflict.
docker stop autobahn_fs >nul 2>&1
docker rm autobahn_fs >nul 2>&1

REM Start the fuzzingserver detached. Bind 9001 to host. Mount spec
REM read-only and reports as the writable output dir.
REM
REM We bind-mount tools/fuzzing.py over the in-image copy — same patch
REM the server bat uses. It calls createAgentCaseReportJSON inside
REM logCase, which is a FuzzingFactory base-class method shared by both
REM the fuzzingclient and fuzzingserver factories — so each /runCase's
REM per-case .json lands under /reports as the case completes, instead
REM of only when /updateReports fires at the end. `ls trace/autobahn-
REM report | wc -l` is then a live progress meter and a mid-run kill
REM leaves partial results. (We do NOT mount case12_x_x.py — that
REM patches the per-case WAITSECS the autobahn *client* uses, which is
REM a fuzzingclient-mode concept; here autobahn is the server.)
set FUZZING_PATCH=%ROOT%\tools\fuzzing.py
echo Starting Autobahn fuzzingserver in docker...
docker run --rm -d --name autobahn_fs ^
    -p 9001:9001 ^
    -v "%SPEC%:/spec.json" ^
    -v "%REPORT_DIR%:/reports" ^
    -v "%FUZZING_PATCH%:/opt/pypy/site-packages/autobahntestsuite/fuzzing.py" ^
    crossbario/autobahn-testsuite ^
    wstest -m fuzzingserver -s /spec.json > "%SERVER_LOG%" 2>&1
if errorlevel 1 (
    echo ERROR: docker run failed. See %SERVER_LOG%.
    endlocal
    exit /b 1
)

REM Wait for the server to bind. Probe :9001 with a TCP connect via
REM PowerShell; abort if it doesn't come up in 5s.
set FS_READY=0
for /l %%i in (1,1,50) do (
    if "%FS_READY%"=="0" (
        powershell -NoProfile -Command "try { (New-Object System.Net.Sockets.TcpClient('127.0.0.1', 9001)).Close(); exit 0 } catch { exit 1 }" >nul 2>&1
        if not errorlevel 1 set FS_READY=1
        if "%FS_READY%"=="0" (
            powershell -NoProfile -Command "Start-Sleep -Milliseconds 100" >nul
        )
    )
)
if "%FS_READY%"=="0" (
    echo ERROR: fuzzingserver did not bind within 5s. See %SERVER_LOG%.
    docker stop autobahn_fs >nul 2>&1
    endlocal
    exit /b 1
)
echo fuzzingserver bound to 127.0.0.1:9001 — running Phorm client...

set PHORM_MODULES_PATH=%ROOT%\scripts/modules
set PHORM_JIT=1
"%PHORM_EXE%" "%CLIENT_SCRIPT%" > "%CLIENT_LOG%" 2>&1
set CLIENT_RC=%ERRORLEVEL%

echo Stopping fuzzingserver container...
docker stop autobahn_fs >nul 2>&1

echo.
echo --- Autobahn fuzzingserver finished (client rc=%CLIENT_RC%) ---
echo Report:        %REPORT_DIR%\index.html
echo Server log:    %SERVER_LOG%
echo Client log:    %CLIENT_LOG%

endlocal & exit /b %CLIENT_RC%
