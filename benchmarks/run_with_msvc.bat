@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "CC=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.EXE"
set "CXX=%CC%"
set "PYTHONUTF8=1"
if not "%~1"=="default" set "TRITON_CACHE_DIR=C:/Users/21294/.triton_kb/%~1"
if "%~1"=="default" (
  shift
  set "SCRIPT=%~2"
) else (
  set "SCRIPT=%~2"
)
venv\Scripts\python.exe %SCRIPT% %~3
