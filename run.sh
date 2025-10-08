#!/bin/bash
# run.sh - builds and runs the GPU project

# Stop on errors
set -e

# Paths
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$PROJECT_ROOT/build"
CUDA_HOME="$HOME/cuda-12.2"
CONDA_GCC="$HOME/miniconda3/bin/x86_64-conda-linux-gnu-g++"

# Create build dir if it doesn't exist
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Clean previous build
rm -rf CMakeCache.txt CMakeFiles runnable

# Environment variables for CUDA + compilers
export CC="$HOME/miniconda3/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_GCC"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"

# Configure project with Ninja
cmake -G Ninja \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" ..

# Build
ninja

# Run executable
./runnable
