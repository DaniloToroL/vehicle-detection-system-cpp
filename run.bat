@echo off
REM Launcher script that sets up MSYS2 environment and runs the executable

REM Add MSYS2 to PATH
set "PATH=D:\msys64\mingw64\bin;D:\msys64\usr\bin;%PATH%"

REM Set OpenCV environment variables
set OPENCV_FFMPEG_READ_ATTEMPTS=100000

REM Change to script directory
cd /d "%~dp0"

REM Run the executable with all arguments
build\bin\VehicleDetectionSystem.exe %*

