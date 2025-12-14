#!/bin/bash
# Build script for ACO-TSP Parallel project

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$PROJECT_ROOT/src"
BIN_DIR="$PROJECT_ROOT/bin"
INCLUDE_DIR="$PROJECT_ROOT/include"

# Create bin directory
mkdir -p "$BIN_DIR"

# Compiler flags
CC="gcc"
NVCC="nvcc"
CFLAGS="-O3 -Wall -I$INCLUDE_DIR"
CFLAGS_OMP="-fopenmp"
LDFLAGS="-lm"
NVCC_FLAGS="-O3 -I$INCLUDE_DIR -arch=sm_60"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${GREEN}[BUILD]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

build_sequential() {
    print_status "Building sequential version..."
    $CC $CFLAGS -o "$BIN_DIR/aco_sequential" "$SRC_DIR/sequential/aco_sequential.c" $LDFLAGS
    print_status "Sequential build complete: $BIN_DIR/aco_sequential"
}

build_openmp() {
    print_status "Building OpenMP version..."
    $CC $CFLAGS $CFLAGS_OMP -o "$BIN_DIR/aco_openmp" "$SRC_DIR/openmp/aco_openmp.c" $LDFLAGS
    print_status "OpenMP build complete: $BIN_DIR/aco_openmp"
}

build_cuda() {
    if ! command -v nvcc &> /dev/null; then
        print_warning "CUDA compiler (nvcc) not found. Skipping CUDA build."
        return 1
    fi
    
    print_status "Building CUDA version..."
    $NVCC $NVCC_FLAGS -o "$BIN_DIR/aco_cuda" "$SRC_DIR/cuda/aco_cuda.cu"
    print_status "CUDA build complete: $BIN_DIR/aco_cuda"
}

build_mpi() {
    if ! command -v mpicc &> /dev/null; then
        print_warning "MPI compiler (mpicc) not found. Skipping MPI build."
        return 1
    fi
    
    print_status "Building MPI version..."
    mpicc $CFLAGS -o "$BIN_DIR/aco_mpi" "$SRC_DIR/mpi/aco_mpi.c" $LDFLAGS
    print_status "MPI build complete: $BIN_DIR/aco_mpi"
}

build_all() {
    print_status "Building all versions..."
    build_sequential
    build_openmp
    build_cuda || true
    build_mpi || true
    print_status "Build complete!"
}

clean() {
    print_status "Cleaning build artifacts..."
    rm -rf "$BIN_DIR"/*
    print_status "Clean complete"
}

# Main
case "${1:-all}" in
    sequential)
        build_sequential
        ;;
    openmp)
        build_openmp
        ;;
    cuda)
        build_cuda
        ;;
    mpi)
        build_mpi
        ;;
    all)
        build_all
        ;;
    clean)
        clean
        ;;
    *)
        echo "Usage: $0 {sequential|openmp|cuda|mpi|all|clean}"
        exit 1
        ;;
esac
