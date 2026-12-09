@call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
@cd /d "%~dp0..\trace"
cl /nologo /D_DEBUG /MDd /Zi crt_dbg1.c /Fecrt_dbg1.exe
