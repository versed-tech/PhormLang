@echo off
REM Prefer performant (P) cores on hybrid CPUs -- see prefer_performant_sched.ps1.
REM Usage: tools\prefer_performant_sched.bat [--check]
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
cd /d "%ROOT%"
set "CHECK="
if /I "%~1"=="--check" set "CHECK=-Check"
if /I "%~1"=="-Check" set "CHECK=-Check"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\tools\prefer_performant_sched.ps1" %CHECK%
exit /b %ERRORLEVEL%
