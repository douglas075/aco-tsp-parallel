#!/bin/bash
# Run script for ACO-TSP Parallel project

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="$PROJECT_ROOT/bin"
DATA_DIR="$PROJECT_ROOT/data"
RESULTS_DIR="$PROJECT_ROOT/results"

mkdir -p "$RESULTS_DIR"

print_usage() {
    echo "Usage: $0 <version> <tsp_file> [options]"
    echo ""
    echo "Versions:"
    echo "  sequential  - Run sequential baseline"
    echo "  openmp      - Run OpenMP parallel version"
    echo "  cuda        - Run CUDA GPU version"
    echo "  mpi         - Run MPI distributed version"
    echo ""
    echo "Options (passed to the executable):"
    echo "  -n <num_ants>      Number of ants (default: 50)"
    echo "  -i <iterations>    Maximum iterations (default: 1000)"
    echo "  -t <threads>       Number of threads (OpenMP only)"
    echo "  -a <alpha>         Pheromone influence (default: 1.0)"
    echo "  -b <beta>          Heuristic influence (default: 5.0)"
    echo "  -r <rho>           Evaporation rate (default: 0.5)"
    echo "  -s <seed>          Random seed (default: 42)"
    echo "  -c <file>          Save convergence data to file"
    echo "  --random <n>       Generate random instance with n cities"
    echo ""
    echo "Examples:"
    echo "  $0 sequential data/static/berlin52.tsp"
    echo "  $0 openmp data/static/berlin52.tsp -t 8 -n 100"
    echo "  $0 cuda data/static/kroA100.tsp -i 500"
}

if [ $# -lt 2 ]; then
    print_usage
    exit 1
fi

VERSION=$1
TSP_FILE=$2
shift 2

# Resolve TSP file path
if [[ ! "$TSP_FILE" = /* ]]; then
    TSP_FILE="$PROJECT_ROOT/$TSP_FILE"
fi

case "$VERSION" in
    sequential)
        if [ ! -f "$BIN_DIR/aco_sequential" ]; then
            echo "Error: Sequential binary not found. Run ./scripts/build.sh sequential first."
            exit 1
        fi
        "$BIN_DIR/aco_sequential" "$TSP_FILE" "$@"
        ;;
    openmp)
        if [ ! -f "$BIN_DIR/aco_openmp" ]; then
            echo "Error: OpenMP binary not found. Run ./scripts/build.sh openmp first."
            exit 1
        fi
        "$BIN_DIR/aco_openmp" "$TSP_FILE" "$@"
        ;;
    cuda)
        if [ ! -f "$BIN_DIR/aco_cuda" ]; then
            echo "Error: CUDA binary not found. Run ./scripts/build.sh cuda first."
            exit 1
        fi
        "$BIN_DIR/aco_cuda" "$TSP_FILE" "$@"
        ;;
    mpi)
        if [ ! -f "$BIN_DIR/aco_mpi" ]; then
            echo "Error: MPI binary not found. Run ./scripts/build.sh mpi first."
            exit 1
        fi
        NPROCS=${NPROCS:-4}
        mpirun -np $NPROCS "$BIN_DIR/aco_mpi" "$TSP_FILE" "$@"
        ;;
    *)
        echo "Unknown version: $VERSION"
        print_usage
        exit 1
        ;;
esac
