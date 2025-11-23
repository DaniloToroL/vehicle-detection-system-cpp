@echo off
setlocal enabledelayedexpansion
REM Build script for Vehicle Detection System (C++) on Windows

echo ==========================================
echo Building Vehicle Detection System (C++)
echo ==========================================

REM Create build directory
if not exist build mkdir build
cd build

REM Detect available generator
echo Checking for available build tools...

REM Check for MinGW Makefiles first (most common on Windows without VS)
REM Prioritize MSYS2 if available
if exist "D:\msys64\mingw64\bin\gcc.exe" (
    REM Add MSYS2 to PATH first to ensure it's used
    set "PATH=D:\msys64\mingw64\bin;D:\msys64\usr\bin;%PATH%"
    echo Found: MSYS2 MinGW/GCC
    echo.
    echo Configuring with CMake...
    cmake .. -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="D:/msys64/mingw64/bin/gcc.exe" -DCMAKE_CXX_COMPILER="D:/msys64/mingw64/bin/g++.exe"
    if !ERRORLEVEL! neq 0 (
        echo ERROR: CMake configuration failed!
        pause
        exit /b 1
    )
    echo.
    echo Building...
    cmake --build .
    if !ERRORLEVEL! neq 0 (
        echo ERROR: Build failed!
        pause
        exit /b 1
    )
    REM Copy ALL DLLs after build
    echo.
    echo Copying all required DLLs...
    powershell -ExecutionPolicy Bypass -File "%~dp0copy_all_dlls.ps1"
    goto :success
)

REM Check for Visual Studio 2022
cmake .. -G "Visual Studio 17 2022" -A x64 >nul 2>&1
if %ERRORLEVEL% == 0 (
    echo Found: Visual Studio 2022
    echo.
    echo Configuring with CMake...
    cmake .. -G "Visual Studio 17 2022" -A x64
    if !ERRORLEVEL! neq 0 (
        echo ERROR: CMake configuration failed!
        pause
        exit /b 1
    )
    echo.
    echo Building...
    cmake --build . --config Release
    if !ERRORLEVEL! neq 0 (
        echo ERROR: Build failed!
        pause
        exit /b 1
    )
    goto :success
)

REM Check for Visual Studio 2019
cmake .. -G "Visual Studio 16 2019" -A x64 >nul 2>&1
if %ERRORLEVEL% == 0 (
    echo Found: Visual Studio 2019
    echo.
    echo Configuring with CMake...
    cmake .. -G "Visual Studio 16 2019" -A x64
    if !ERRORLEVEL! neq 0 (
        echo ERROR: CMake configuration failed!
        pause
        exit /b 1
    )
    echo.
    echo Building...
    cmake --build . --config Release
    if !ERRORLEVEL! neq 0 (
        echo ERROR: Build failed!
        pause
        exit /b 1
    )
    goto :success
)

REM Fallback: Try default generator
echo No specific generator found, trying default...
echo.
echo Configuring with CMake...
cmake .. -DCMAKE_BUILD_TYPE=Release
if !ERRORLEVEL! neq 0 (
    echo.
    echo ERROR: CMake configuration failed!
    echo.
    echo You need to install one of the following:
    echo 1. Visual Studio 2022 with "Desktop development with C++"
    echo 2. MinGW-w64 (add to PATH)
    echo 3. Visual Studio Build Tools
    echo.
    echo See BUILD_INSTRUCTIONS.md for details.
    pause
    exit /b 1
)
echo.
echo Building...
cmake --build .
if !ERRORLEVEL! neq 0 (
    echo ERROR: Build failed!
    pause
    exit /b 1
)

:success
echo.
echo ==========================================
echo Build complete!
echo ==========================================
if exist bin\Release\VehicleDetectionSystem.exe (
    echo Executable: build\bin\Release\VehicleDetectionSystem.exe
    echo.
    echo Usage:
    echo   build\bin\Release\VehicleDetectionSystem.exe --input samples\traffic.mp4
) else if exist bin\VehicleDetectionSystem.exe (
    echo Executable: build\bin\VehicleDetectionSystem.exe
    echo.
    echo Usage:
    echo   build\bin\VehicleDetectionSystem.exe --input samples\traffic.mp4
) else (
    echo Executable location may vary. Check build\bin\ directory.
)
echo.

pause
