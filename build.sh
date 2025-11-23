#!/bin/bash

# Build script for Vehicle Detection System (C++)

set -e

echo "=========================================="
echo "Building Vehicle Detection System (C++)"
echo "=========================================="

# Create build directory
mkdir -p build
cd build

# Configure with CMake
echo "Configuring with CMake..."
cmake .. -DCMAKE_BUILD_TYPE=Release

# Build
echo "Building..."
cmake --build . --config Release -j$(nproc)

echo ""
echo "=========================================="
echo "Build complete!"
echo "=========================================="
echo "Executable: build/bin/VehicleDetectionSystem"
echo ""
echo "Usage:"
echo "  ./build/bin/VehicleDetectionSystem --input samples/traffic.mp4"
echo ""

