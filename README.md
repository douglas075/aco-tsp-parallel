# ACO-TSP Parallel

**Parallel Ant Colony Optimization for Traveling Salesman Problem**

Team 18 - Parallel Programming Final Project

## Team Members
- R14944011 盧韋仲
- B12902003 馬定璿
- B12902075 沈柏宏

## Project Overview

This project implements Ant Colony Optimization (ACO) algorithm for solving the Traveling Salesman Problem (TSP), with both sequential and parallel implementations using:
- **CUDA** - GPU acceleration
- **OpenMP** - Multi-threading on CPU
- **MPI** - Multi-colony distributed parallelization

### Features
- Static TSP solving
- Dynamic TSP support (environment changes during execution)
- Multiple parallelization strategies
- Comprehensive benchmarking suite
- Visualization tools

## Project Structure

```
aco-tsp-parallel/
├── src/
│   ├── sequential/     # Baseline serial implementation
│   ├── cuda/           # CUDA GPU implementation
│   ├── openmp/         # OpenMP multi-threaded implementation
│   └── mpi/            # MPI distributed implementation
├── include/            # Common header files
├── data/
│   ├── static/         # Static TSP benchmark instances
│   └── dynamic/        # Dynamic TSP test cases
├── scripts/            # Build and run scripts
├── results/            # Benchmark results
├── visualization/      # Visualization tools
└── tests/              # Unit tests
```

## Quick Start

### Prerequisites
- GCC 9+ with OpenMP support
- CUDA Toolkit 11.0+ (for GPU version)
- OpenMPI (for distributed version)
- Python 3.8+ (for visualization)

### Build

```bash
# Build all versions
./scripts/build.sh all

# Build specific version
./scripts/build.sh sequential
./scripts/build.sh cuda
./scripts/build.sh openmp
```

### Run

```bash
# Run sequential version
./scripts/run.sh sequential data/static/berlin52.tsp

# Run CUDA version
./scripts/run.sh cuda data/static/berlin52.tsp

# Run OpenMP version with 8 threads
./scripts/run.sh openmp data/static/berlin52.tsp 8
```

### Benchmark

```bash
# Run full benchmark suite
./scripts/benchmark.sh

# Run specific benchmark
./scripts/benchmark.sh scalability
./scripts/benchmark.sh comparison
```

## Algorithm Overview

### ACO Parameters
- `alpha` - Pheromone influence factor
- `beta` - Heuristic (distance) influence factor
- `rho` - Evaporation rate
- `Q` - Pheromone deposit constant
- `num_ants` - Number of ants per iteration
- `max_iterations` - Maximum iterations

### Parallelization Strategies

1. **Ant-level parallelism**: Each ant constructs its tour independently
2. **City-level parallelism**: Parallelize probability calculation for next city selection
3. **Pheromone update parallelism**: Parallel pheromone matrix updates
4. **Multi-colony**: Multiple colonies evolve independently and exchange information

## Benchmarks

We use standard TSPLIB instances:
- `berlin52` - 52 cities
- `kroA100` - 100 cities
- `ch150` - 150 cities
- `a280` - 280 cities
- `pcb442` - 442 cities

## License

MIT License
