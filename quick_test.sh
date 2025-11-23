#!/bin/bash
# Quick test script

echo "=== Testing VehicleDetectionSystem ==="
echo ""

# Test 1: Check if executable exists
echo "Test 1: Checking executable..."
if [ -f "./build/bin/VehicleDetectionSystem.exe" ]; then
    echo "✓ Executable found"
    ls -lh ./build/bin/VehicleDetectionSystem.exe
else
    echo "✗ Executable NOT found"
    exit 1
fi
echo ""

# Test 2: Check if video exists
echo "Test 2: Checking video file..."
if [ -f "./samples/video.mp4" ]; then
    echo "✓ Video file found"
    ls -lh ./samples/video.mp4
else
    echo "✗ Video file NOT found"
    exit 1
fi
echo ""

# Test 3: Check if ONNX model exists
echo "Test 3: Checking ONNX model..."
if [ -f "./yolo11n.onnx" ]; then
    echo "✓ ONNX model found"
    ls -lh ./yolo11n.onnx
else
    echo "✗ ONNX model NOT found - this will cause an error"
fi
echo ""

# Test 4: Try --help
echo "Test 4: Testing --help flag..."
./build/bin/VehicleDetectionSystem.exe --help 2>&1
HELP_EXIT=$?
echo "Exit code: $HELP_EXIT"
echo ""

# Test 5: Try running with video
if [ $HELP_EXIT -eq 0 ] || [ $HELP_EXIT -eq 1 ]; then
    echo "Test 5: Running with video (this may take a while)..."
    echo "Command: ./build/bin/VehicleDetectionSystem.exe --input ./samples/video.mp4 --no-display"
    echo ""
    ./build/bin/VehicleDetectionSystem.exe --input ./samples/video.mp4 --no-display 2>&1
    RUN_EXIT=$?
    echo ""
    echo "Exit code: $RUN_EXIT"
    
    if [ -f "./output/result.mp4" ]; then
        echo "✓ Output file created!"
        ls -lh ./output/result.mp4
    else
        echo "✗ No output file created"
    fi
else
    echo "Skipping video test - executable seems to have issues"
fi

echo ""
echo "=== Test Complete ==="

