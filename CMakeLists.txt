cmake_minimum_required(VERSION 3.16)

# Force use of MSYS2 compiler if available (must be set before project())
if(WIN32 AND EXISTS "D:/msys64/mingw64/bin/gcc.exe")
    set(CMAKE_C_COMPILER "D:/msys64/mingw64/bin/gcc.exe" CACHE PATH "C compiler" FORCE)
    set(CMAKE_CXX_COMPILER "D:/msys64/mingw64/bin/g++.exe" CACHE PATH "CXX compiler" FORCE)
    set(CMAKE_RC_COMPILER "D:/msys64/mingw64/bin/windres.exe" CACHE PATH "RC compiler" FORCE)
    message(STATUS "Using MSYS2 MinGW compiler")
endif()

project(VehicleDetectionSystem VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Find packages
find_package(OpenCV REQUIRED)
find_package(yaml-cpp QUIET)
if(NOT yaml-cpp_FOUND)
    # Try alternative method
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(YAML_CPP REQUIRED yaml-cpp)
    include_directories(${YAML_CPP_INCLUDE_DIRS})
    link_directories(${YAML_CPP_LIBRARY_DIRS})
else()
    include_directories(${yaml-cpp_INCLUDE_DIRS})
endif()

# Try to find ONNX Runtime
option(USE_ONNXRUNTIME "Use ONNX Runtime for inference" ON)
if(USE_ONNXRUNTIME)
    find_package(onnxruntime QUIET)
endif()

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${yaml-cpp_INCLUDE_DIRS})

# ONNX Runtime
if(USE_ONNXRUNTIME)
    if(onnxruntime_FOUND)
        include_directories(${onnxruntime_INCLUDE_DIRS})
        add_definitions(-DONNXRUNTIME_FOUND)
        message(STATUS "ONNX Runtime found")
    else()
        # Try to find it manually
        if(DEFINED ENV{ONNXRUNTIME_ROOT})
            set(ONNXRUNTIME_ROOT $ENV{ONNXRUNTIME_ROOT})
        endif()
        
        find_path(ONNXRUNTIME_INCLUDE_DIR
            NAMES onnxruntime_cxx_api.h
            PATHS
            ${ONNXRUNTIME_ROOT}/include
            /usr/local/include
            /usr/include
            ${CMAKE_SOURCE_DIR}/third_party/onnxruntime/include
        )
        find_library(ONNXRUNTIME_LIBRARY
            NAMES onnxruntime
            PATHS
            ${ONNXRUNTIME_ROOT}/lib
            /usr/local/lib
            /usr/lib
            ${CMAKE_SOURCE_DIR}/third_party/onnxruntime/lib
        )
        if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
            include_directories(${ONNXRUNTIME_INCLUDE_DIR})
            add_definitions(-DONNXRUNTIME_FOUND)
            message(STATUS "ONNX Runtime found manually")
        else()
            message(WARNING "ONNX Runtime not found. Using OpenCV DNN fallback.")
            message(STATUS "  To use ONNX Runtime, set ONNXRUNTIME_ROOT or install it.")
            add_definitions(-DUSE_OPENCV_DNN)
        endif()
    endif()
else()
    message(STATUS "ONNX Runtime disabled. Using OpenCV DNN.")
    add_definitions(-DUSE_OPENCV_DNN)
endif()

# Source files
set(SOURCES
    src/main.cpp
    src/config.cpp
    src/detector.cpp
    src/tracker.cpp
    src/line_counter.cpp
    src/utils.cpp
    src/video_processor.cpp
)

# Header files
set(HEADERS
    include/config.hpp
    include/detector.hpp
    include/tracker.hpp
    include/line_counter.hpp
    include/utils.hpp
    include/video_processor.hpp
)

# Create executable
add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})

# Link libraries
target_link_libraries(${PROJECT_NAME}
    ${OpenCV_LIBS}
    yaml-cpp
)

# Link ONNX Runtime
if(onnxruntime_FOUND)
    target_link_libraries(${PROJECT_NAME} ${onnxruntime_LIBRARIES})
elseif(ONNXRUNTIME_LIBRARY)
    target_link_libraries(${PROJECT_NAME} ${ONNXRUNTIME_LIBRARY})
endif()

# Compiler-specific options
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W4 /O2)
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -O3)
endif()

# Print configuration
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")

