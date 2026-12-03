@echo off
rem Build di Basalt da sorgente: MSVC 19.44 (VS 2022 BuildTools) + CUDA 13.5 dai wheel pip del venv di toolchain.
rem Uso: build.cmd SRC_DIR "MODELS"   (es. build.cmd C:\PROJECTS\basalt\.work\basalt-v050 "qwen4exp;qwen35")
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul || exit /b 1
set TC=%~dp0venv
set CU=%TC%\Lib\site-packages\nvidia\cu13
set PATH=%TC%\Scripts;%CU%\bin;%CU%\bin\x86_64;%PATH%
set SRC=%~1
set MODELS=%~2
if "%MODELS%"=="" set MODELS=all
cd /d "%SRC%" || exit /b 1
if not exist build\tmp mkdir build\tmp
set TEMP=%SRC%\build\tmp
set TMP=%SRC%\build\tmp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON "-DBASALT_MODELS=%MODELS%" ^
  "-DCUDAToolkit_ROOT=%CU%" "-DCMAKE_CUDA_COMPILER=%CU%\bin\nvcc.exe" || exit /b 2
cmake --build build -j 16 || exit /b 3
exit /b 0
