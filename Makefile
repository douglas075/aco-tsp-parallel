# ACO-TSP Parallel - Makefile
#
# Usage:
#   make           - Build all versions
#   make sequential - Build sequential version
#   make openmp    - Build OpenMP version
#   make cuda      - Build CUDA version
#   make clean     - Clean build artifacts
#   make test      - Run quick test
#   make benchmark - Run benchmarks

# Compilers
CC = gcc
NVCC = nvcc
MPICC = mpicc

# Directories
SRC_DIR = src
BIN_DIR = bin
INCLUDE_DIR = include
DATA_DIR = data/static

# Compiler flags
CFLAGS = -O3 -Wall -I$(INCLUDE_DIR)
LDFLAGS = -lm
OMP_FLAGS = -fopenmp
NVCC_FLAGS = -O3 -I$(INCLUDE_DIR) -arch=sm_60

# Targets
.PHONY: all sequential openmp cuda mpi clean test benchmark help

all: sequential openmp cuda

# Create bin directory
$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# Sequential version
sequential: $(BIN_DIR)
	$(CC) $(CFLAGS) -o $(BIN_DIR)/aco_sequential $(SRC_DIR)/sequential/aco_sequential.c $(LDFLAGS)
	@echo "Built: $(BIN_DIR)/aco_sequential"

# OpenMP version
openmp: $(BIN_DIR)
	$(CC) $(CFLAGS) $(OMP_FLAGS) -o $(BIN_DIR)/aco_openmp $(SRC_DIR)/openmp/aco_openmp.c $(LDFLAGS)
	@echo "Built: $(BIN_DIR)/aco_openmp"

# CUDA version
cuda: $(BIN_DIR)
	@if command -v nvcc > /dev/null 2>&1; then \
		$(NVCC) $(NVCC_FLAGS) -o $(BIN_DIR)/aco_cuda $(SRC_DIR)/cuda/aco_cuda.cu; \
		echo "Built: $(BIN_DIR)/aco_cuda"; \
	else \
		echo "Warning: nvcc not found, skipping CUDA build"; \
	fi

# MPI version
mpi: $(BIN_DIR)
	@if command -v mpicc > /dev/null 2>&1; then \
		$(MPICC) $(CFLAGS) -o $(BIN_DIR)/aco_mpi $(SRC_DIR)/mpi/aco_mpi.c $(LDFLAGS); \
		echo "Built: $(BIN_DIR)/aco_mpi"; \
	else \
		echo "Warning: mpicc not found, skipping MPI build"; \
	fi

# Clean
clean:
	rm -rf $(BIN_DIR)/*
	rm -f results/*.csv
	rm -rf results/convergence_*
	@echo "Cleaned build artifacts"

# Quick test
test: sequential openmp
	@echo "=== Testing Sequential ===" 
	$(BIN_DIR)/aco_sequential $(DATA_DIR)/berlin52.tsp -n 20 -i 100
	@echo ""
	@echo "=== Testing OpenMP ==="
	$(BIN_DIR)/aco_openmp $(DATA_DIR)/berlin52.tsp -n 20 -i 100 -t 4

# Run benchmarks
benchmark: all
	./scripts/benchmark.sh all

# Help
help:
	@echo "ACO-TSP Parallel - Build Targets"
	@echo ""
	@echo "  make           - Build all versions (sequential, openmp, cuda)"
	@echo "  make sequential - Build sequential baseline"
	@echo "  make openmp    - Build OpenMP parallel version"
	@echo "  make cuda      - Build CUDA GPU version"
	@echo "  make mpi       - Build MPI distributed version"
	@echo "  make clean     - Remove build artifacts"
	@echo "  make test      - Run quick test"
	@echo "  make benchmark - Run full benchmarks"
	@echo "  make help      - Show this help"
