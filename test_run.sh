#!/bin/bash
# Test script for running VehicleDetectionSystem in MSYS2

cd /d/dev/robotipy/yoao/vehicle-detection-system-cpp

echo "=========================================="
echo "Testing Vehicle Detection System"
echo "=========================================="
echo ""

# Check if executable exists
if [ ! -f "./build/bin/VehicleDetectionSystem.exe" ]; then
    echo "ERROR: Executable not found!"
    exit 1
fi

# Check if video exists
if [ ! -f "./samples/video.mp4" ]; then
    echo "ERROR: Video file not found: ./samples/video.mp4"
    exit 1
fi

echo "Executable: ./build/bin/VehicleDetectionSystem.exe"
echo "Input video: ./samples/video.mp4"
echo ""
echo "Starting processing..."
echo ""

# Run with output
./build/bin/VehicleDetectionSystem.exe --input ./samples/video.mp4 --no-display

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: Processing completed!"
    if [ -f "./output/result.mp4" ]; then
        echo "Output file created: ./output/result.mp4"
        ls -lh ./output/result.mp4
    fi
else
    echo "ERROR: Process exited with code $EXIT_CODE"
fi
echo "=========================================="

exit $EXIT_CODE

