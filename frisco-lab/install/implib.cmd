@echo off
rem Genera cublas.lib / cublasLt.lib (import lib) dalle DLL del wheel nvidia-cublas, che non le include.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul || exit /b 1
set CU=%~dp0venv\Lib\site-packages\nvidia\cu13
for %%N in (cublas64_13 cublasLt64_13) do call :one %%N || exit /b 1
dir /b "%CU%\lib\x64\*.lib"
exit /b 0

:one
set DLL=%CU%\bin\x86_64\%1.dll
set BASE=%1
set BASE=%BASE:64_13=%
dumpbin /nologo /exports "%DLL%" > "%TEMP%\%1.exp.txt" || exit /b 1
> "%TEMP%\%1.def" echo LIBRARY %1.dll
>> "%TEMP%\%1.def" echo EXPORTS
for /f "skip=19 tokens=4" %%F in ('type "%TEMP%\%1.exp.txt"') do >> "%TEMP%\%1.def" echo     %%F
lib /nologo /def:"%TEMP%\%1.def" /machine:x64 /out:"%CU%\lib\x64\%BASE%.lib" || exit /b 1
exit /b 0
