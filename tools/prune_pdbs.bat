@echo off
REM prune_pdbs.bat <dir> -- delete any .pdb in <dir> of 2 GB or more, before a link.
REM
REM The linker updates an existing PDB in place and never compacts it, so repeated links
REM grow it until the format's limit fails the link (LNK1140 / LNK1201, seen at 6.4 GB on
REM phorm.pdb and conphorm.pdb). MSVC has no size cap for this; deleting the file makes the
REM next link write a fresh one (phorm.pdb is 137 MB fresh). Nothing but debug info is lost,
REM and the link that follows regenerates it.
REM
REM 2,000,000,000 bytes or more = eleven or more digits, or ten with a leading digit of 2+.
REM Compared by digits because IF's numeric comparison is 32-bit and misreads a size past
REM 2 GB; a one-digit comparison is safe.
setlocal EnableDelayedExpansion
if "%~1"=="" exit /b 0
for %%F in ("%~1\*.pdb") do (
    set "SZ=%%~zF"
    set "BIG="
    if not "!SZ:~10,1!"=="" set "BIG=1"
    if not "!SZ:~9,1!"=="" if "!SZ:~0,1!" GEQ "2" set "BIG=1"
    if defined BIG (
        echo prune_pdbs: deleting %%~nxF ^(!SZ! bytes^)
        del /q "%%F"
    )
)
endlocal
exit /b 0
