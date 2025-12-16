/**
 * CUDA Parallel ACO for TSP - C++ Implementation
 * 
 * Parallelization strategies:
 * 1. Ant-level: Each ant runs on a separate thread
 * 2. City-level: Probability calculation parallelized
 * 3. Pheromone update: Matrix operations parallelized
 */

#include <iostream>
#include <iomanip>
#include <string>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <cuda_runtime.h>
#include <curand_kernel.h>

// ============================================================================
// Configuration
// ============================================================================

#define CUDA_MAX_CITIES 1000
#define BLOCK_SIZE 256
#define WARP_SIZE 32

// ============================================================================
// CUDA Error Checking
// ============================================================================

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// ============================================================================
// Device Data Structures
// ============================================================================

typedef struct {
    double alpha;
    double beta;
    double rho;
    double Q;
    double tau_init;
    double tau_min;
    double tau_max;
    int num_ants;
    int num_cities;
} DeviceParams;

// ============================================================================
// CUDA Kernels
// ============================================================================

/**
 * Initialize curand states for random number generation
 */
__global__ void init_curand_states(curandState* states, int n, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}

/**
 * Initialize pheromone matrix
 */
__global__ void init_pheromone_kernel(double* pheromone, int n, double tau_init) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * n;
    if (idx < total) {
        pheromone[idx] = tau_init;
    }
}

/**
 * Reset ants for new iteration
 */
__global__ void reset_ants_kernel(int* tours, bool* visited, double* tour_costs,
                                   int* tour_lengths, int* current_cities,
                                   int num_ants, int num_cities, curandState* states) {
    int ant_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_id >= num_ants) return;
    
    // Random starting city
    int start = curand(&states[ant_id]) % num_cities;
    
    // Reset ant state
    tour_costs[ant_id] = 0.0;
    tour_lengths[ant_id] = 1;
    current_cities[ant_id] = start;
    tours[ant_id * num_cities] = start;
    
    // Reset visited array
    for (int i = 0; i < num_cities; i++) {
        visited[ant_id * num_cities + i] = (i == start);
    }
}

/**
 * Construct one step of tour for all ants
 * Each ant selects the next city based on probabilities
 */
__global__ void construct_step_kernel(
    int* tours, bool* visited, double* tour_costs,
    int* tour_lengths, int* current_cities,
    double* pheromone, double* distance, double* heuristic,
    int num_ants, int num_cities,
    double alpha, double beta,
    curandState* states)
{
    int ant_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_id >= num_ants) return;
    
    int current = current_cities[ant_id];
    int base_visited = ant_id * num_cities;
    
    // Calculate probabilities for all unvisited cities
    double probs[CUDA_MAX_CITIES];
    double total_prob = 0.0;
    
    for (int j = 0; j < num_cities; j++) {
        if (!visited[base_visited + j]) {
            int edge_idx = current * num_cities + j;
            double tau = pheromone[edge_idx];
            double eta = heuristic[edge_idx];
            probs[j] = pow(tau, alpha) * pow(eta, beta);
            total_prob += probs[j];
        } else {
            probs[j] = 0.0;
        }
    }
    
    if (total_prob <= 0.0) return;
    
    // Roulette wheel selection
    double rand_val = curand_uniform_double(&states[ant_id]) * total_prob;
    double cumulative = 0.0;
    int next_city = -1;
    
    for (int j = 0; j < num_cities; j++) {
        if (!visited[base_visited + j]) {
            cumulative += probs[j];
            if (cumulative >= rand_val) {
                next_city = j;
                break;
            }
        }
    }
    
    // Fallback
    if (next_city < 0) {
        for (int j = 0; j < num_cities; j++) {
            if (!visited[base_visited + j]) {
                next_city = j;
                break;
            }
        }
    }
    
    if (next_city >= 0) {
        // Update ant state
        int len = tour_lengths[ant_id];
        tours[ant_id * num_cities + len] = next_city;
        tour_lengths[ant_id] = len + 1;
        visited[base_visited + next_city] = true;
        tour_costs[ant_id] += distance[current * num_cities + next_city];
        current_cities[ant_id] = next_city;
    }
}

/**
 * Complete tours by adding return to start
 */
__global__ void complete_tours_kernel(
    int* tours, double* tour_costs, double* distance,
    int num_ants, int num_cities)
{
    int ant_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_id >= num_ants) return;
    
    int last_city = tours[ant_id * num_cities + num_cities - 1];
    int start_city = tours[ant_id * num_cities];
    tour_costs[ant_id] += distance[last_city * num_cities + start_city];
}

/**
 * Find best ant in iteration using parallel reduction
 */
__global__ void find_best_ant_kernel(
    double* tour_costs, int* best_idx, double* best_cost,
    int num_ants)
{
    extern __shared__ double s_costs[];
    int* s_idx = (int*)&s_costs[blockDim.x];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load to shared memory
    if (idx < num_ants) {
        s_costs[tid] = tour_costs[idx];
        s_idx[tid] = idx;
    } else {
        s_costs[tid] = DBL_MAX;
        s_idx[tid] = -1;
    }
    __syncthreads();
    
    // Reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_costs[tid + s] < s_costs[tid]) {
                s_costs[tid] = s_costs[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    
    // Write result
    if (tid == 0) {
        if (s_costs[0] < *best_cost) {
            *best_cost = s_costs[0];
            *best_idx = s_idx[0];
        }
    }
}

/**
 * Evaporate pheromone
 */
__global__ void evaporate_pheromone_kernel(
    double* pheromone, int n, double rho, double tau_min)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * n;
    if (idx < total) {
        pheromone[idx] *= (1.0 - rho);
        if (pheromone[idx] < tau_min) {
            pheromone[idx] = tau_min;
        }
    }
}

/**
 * Deposit pheromone from one ant's tour
 */
__global__ void deposit_pheromone_kernel(
    double* pheromone, int* tour, double tour_cost,
    int num_cities, double Q, double tau_max)
{
    int step = blockIdx.x * blockDim.x + threadIdx.x;
    if (step >= num_cities) return;
    
    double delta = Q / tour_cost;
    int from = tour[step];
    int to = tour[(step + 1) % num_cities];
    
    // Atomic add for pheromone deposit
    atomicAdd(&pheromone[from * num_cities + to], delta);
    atomicAdd(&pheromone[to * num_cities + from], delta);
}

/**
 * Deposit pheromone from all ants
 */
__global__ void deposit_all_pheromone_kernel(
    double* pheromone, int* tours, double* tour_costs,
    int num_ants, int num_cities, double Q, double tau_max)
{
    int ant_id = blockIdx.y;
    int step = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (ant_id >= num_ants || step >= num_cities) return;
    
    double delta = Q / tour_costs[ant_id];
    int base = ant_id * num_cities;
    int from = tours[base + step];
    int to = tours[base + (step + 1) % num_cities];
    
    atomicAdd(&pheromone[from * num_cities + to], delta);
    atomicAdd(&pheromone[to * num_cities + from], delta);
}

/**
 * Clamp pheromone values to max
 */
__global__ void clamp_pheromone_kernel(double* pheromone, int n, double tau_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * n;
    if (idx < total) {
        if (pheromone[idx] > tau_max) {
            pheromone[idx] = tau_max;
        }
    }
}

// ============================================================================
// Host Functions
// ============================================================================

typedef struct {
    int num_cities;
    double* h_distance;
    double* h_pheromone;
    double* h_heuristic;
    
    // Device arrays
    double* d_distance;
    double* d_pheromone;
    double* d_heuristic;
    int* d_tours;
    bool* d_visited;
    double* d_tour_costs;
    int* d_tour_lengths;
    int* d_current_cities;
    curandState* d_states;
    
    // Best solution
    int* d_best_tour;
    double* d_best_cost;
    int* d_best_idx;
} ACO_CUDA_Context;

void init_cuda_context(ACO_CUDA_Context* ctx, int num_cities, int num_ants,
                       double* distance, double* heuristic) {
    ctx->num_cities = num_cities;
    int n = num_cities;
    int matrix_size = n * n * sizeof(double);
    int tours_size = num_ants * n * sizeof(int);
    int visited_size = num_ants * n * sizeof(bool);
    
    // Allocate device memory
    CUDA_CHECK(cudaMalloc(&ctx->d_distance, matrix_size));
    CUDA_CHECK(cudaMalloc(&ctx->d_pheromone, matrix_size));
    CUDA_CHECK(cudaMalloc(&ctx->d_heuristic, matrix_size));
    CUDA_CHECK(cudaMalloc(&ctx->d_tours, tours_size));
    CUDA_CHECK(cudaMalloc(&ctx->d_visited, visited_size));
    CUDA_CHECK(cudaMalloc(&ctx->d_tour_costs, num_ants * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ctx->d_tour_lengths, num_ants * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ctx->d_current_cities, num_ants * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ctx->d_states, num_ants * sizeof(curandState)));
    CUDA_CHECK(cudaMalloc(&ctx->d_best_tour, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ctx->d_best_cost, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ctx->d_best_idx, sizeof(int)));
    
    // Copy distance and heuristic matrices
    CUDA_CHECK(cudaMemcpy(ctx->d_distance, distance, matrix_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_heuristic, heuristic, matrix_size, cudaMemcpyHostToDevice));
}

void free_cuda_context(ACO_CUDA_Context* ctx) {
    cudaFree(ctx->d_distance);
    cudaFree(ctx->d_pheromone);
    cudaFree(ctx->d_heuristic);
    cudaFree(ctx->d_tours);
    cudaFree(ctx->d_visited);
    cudaFree(ctx->d_tour_costs);
    cudaFree(ctx->d_tour_lengths);
    cudaFree(ctx->d_current_cities);
    cudaFree(ctx->d_states);
    cudaFree(ctx->d_best_tour);
    cudaFree(ctx->d_best_cost);
    cudaFree(ctx->d_best_idx);
}

// ============================================================================
// Host-side utility functions (from sequential)
// ============================================================================

#include "../../include/aco_types.h"
#include "../../include/tsp_io.h"

// ============================================================================
// Main ACO CUDA Algorithm
// ============================================================================

struct ACOResult_CUDA {
    double total_time = 0.0;
    double construction_time = 0.0;
    double update_time = 0.0;
    double best_cost = 0.0;
    int iterations = 0;
    double* convergence = nullptr;
    int convergence_length = 0;
};

ACOResult_CUDA run_aco_cuda(TSPGraph* graph, ACOParams* params) {
    ACOResult_CUDA result{};
    int n = graph->num_cities;
    int num_ants = params->num_ants;
    
    std::cout << "Initializing CUDA ACO..." << std::endl;
    
    // Flatten matrices for GPU
    double* h_distance = (double*)malloc(n * n * sizeof(double));
    double* h_heuristic = (double*)malloc(n * n * sizeof(double));
    double* h_pheromone = (double*)malloc(n * n * sizeof(double));
    int* h_best_tour = (int*)malloc(n * sizeof(int));
    double* h_tour_costs = (double*)malloc(num_ants * sizeof(double));
    int* h_tours = (int*)malloc(num_ants * n * sizeof(int));
    
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            h_distance[i * n + j] = graph->distance[i][j];
            h_heuristic[i * n + j] = graph->heuristic[i][j];
        }
    }
    
    // Initialize CUDA context
    ACO_CUDA_Context ctx;
    init_cuda_context(&ctx, n, num_ants, h_distance, h_heuristic);
    
    // Kernel configurations
    int blocks_ants = (num_ants + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocks_matrix = (n * n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocks_cities = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    // Initialize curand states
    init_curand_states<<<blocks_ants, BLOCK_SIZE>>>(ctx.d_states, num_ants, params->seed);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Initialize pheromone
    init_pheromone_kernel<<<blocks_matrix, BLOCK_SIZE>>>(ctx.d_pheromone, n, params->tau_init);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Initialize best cost
    double init_best = DBL_MAX;
    CUDA_CHECK(cudaMemcpy(ctx.d_best_cost, &init_best, sizeof(double), cudaMemcpyHostToDevice));
    
    // Convergence tracking
    result.convergence = (double*)malloc(params->max_iterations * sizeof(double));
    
    double best_global_cost = DBL_MAX;
    
    // Timing
    cudaEvent_t start, stop, construct_end, update_end;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventCreate(&construct_end);
    cudaEventCreate(&update_end);
    
    float construction_time = 0.0f, update_time = 0.0f;
    
    cudaEventRecord(start);
    
    std::cout << "Starting CUDA ACO: " << num_ants << " ants, " 
              << params->max_iterations << " iterations" << std::endl;
    
    // Main loop
    for (int iter = 0; iter < params->max_iterations; iter++) {
        // Reset ants
        reset_ants_kernel<<<blocks_ants, BLOCK_SIZE>>>(
            ctx.d_tours, ctx.d_visited, ctx.d_tour_costs,
            ctx.d_tour_lengths, ctx.d_current_cities,
            num_ants, n, ctx.d_states);
        
        // Construct tours step by step
        for (int step = 0; step < n - 1; step++) {
            construct_step_kernel<<<blocks_ants, BLOCK_SIZE>>>(
                ctx.d_tours, ctx.d_visited, ctx.d_tour_costs,
                ctx.d_tour_lengths, ctx.d_current_cities,
                ctx.d_pheromone, ctx.d_distance, ctx.d_heuristic,
                num_ants, n, params->alpha, params->beta, ctx.d_states);
        }
        
        // Complete tours
        complete_tours_kernel<<<blocks_ants, BLOCK_SIZE>>>(
            ctx.d_tours, ctx.d_tour_costs, ctx.d_distance, num_ants, n);
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Find best ant
        CUDA_CHECK(cudaMemcpy(h_tour_costs, ctx.d_tour_costs, 
                              num_ants * sizeof(double), cudaMemcpyDeviceToHost));
        
        int best_ant_idx = 0;
        double best_iter_cost = h_tour_costs[0];
        for (int k = 1; k < num_ants; k++) {
            if (h_tour_costs[k] < best_iter_cost) {
                best_iter_cost = h_tour_costs[k];
                best_ant_idx = k;
            }
        }
        
        if (best_iter_cost < best_global_cost) {
            best_global_cost = best_iter_cost;
            // Copy best tour
            CUDA_CHECK(cudaMemcpy(h_best_tour, ctx.d_tours + best_ant_idx * n,
                                  n * sizeof(int), cudaMemcpyDeviceToHost));
        }
        
        // Evaporate pheromone
        evaporate_pheromone_kernel<<<blocks_matrix, BLOCK_SIZE>>>(
            ctx.d_pheromone, n, params->rho, params->tau_min);
        
        // Deposit pheromone from all ants
        dim3 grid_deposit(blocks_cities, num_ants);
        deposit_all_pheromone_kernel<<<grid_deposit, BLOCK_SIZE>>>(
            ctx.d_pheromone, ctx.d_tours, ctx.d_tour_costs,
            num_ants, n, params->Q, params->tau_max);
        
        // Elitist update (deposit extra for best tour)
        if (params->use_elitist && best_global_cost < DBL_MAX) {
            CUDA_CHECK(cudaMemcpy(ctx.d_best_tour, h_best_tour, n * sizeof(int), cudaMemcpyHostToDevice));
            for (int e = 0; e < params->elitist_weight; e++) {
                deposit_pheromone_kernel<<<blocks_cities, BLOCK_SIZE>>>(
                    ctx.d_pheromone, ctx.d_best_tour, best_global_cost,
                    n, params->Q, params->tau_max);
            }
        }
        
        // Clamp pheromone
        clamp_pheromone_kernel<<<blocks_matrix, BLOCK_SIZE>>>(
            ctx.d_pheromone, n, params->tau_max);
        
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Record convergence
        result.convergence[iter] = best_global_cost;
        result.convergence_length = iter + 1;
        
        // Progress report
        if ((iter + 1) % 100 == 0 || iter == 0) {
            std::cout << "  Iteration " << std::setw(4) << (iter + 1) 
                      << ": Best = " << std::fixed << std::setprecision(2) 
                      << best_global_cost << std::endl;
        }
    }
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float total_ms;
    cudaEventElapsedTime(&total_ms, start, stop);
    
    result.total_time = total_ms / 1000.0;
    result.best_cost = best_global_cost;
    result.iterations = params->max_iterations;
    
    std::cout << "\n=== ACO CUDA Results ===" << std::endl;
    std::cout << "Best tour cost: " << std::fixed << std::setprecision(2) 
              << best_global_cost << std::endl;
    std::cout << "Total time: " << std::fixed << std::setprecision(4) 
              << result.total_time << " seconds" << std::endl;
    
    // Cleanup
    free_cuda_context(&ctx);
    free(h_distance);
    free(h_heuristic);
    free(h_pheromone);
    free(h_best_tour);
    free(h_tour_costs);
    free(h_tours);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(construct_end);
    cudaEventDestroy(update_end);
    
    return result;
}

// ============================================================================
// Main Entry Point
// ============================================================================

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " <tsp_file> [options]" << std::endl;
    std::cout << "\nOptions:" << std::endl;
    std::cout << "  -n <num_ants>      Number of ants (default: 50)" << std::endl;
    std::cout << "  -i <iterations>    Maximum iterations (default: 1000)" << std::endl;
    std::cout << "  -a <alpha>         Pheromone influence (default: 1.0)" << std::endl;
    std::cout << "  -b <beta>          Heuristic influence (default: 5.0)" << std::endl;
    std::cout << "  -r <rho>           Evaporation rate (default: 0.5)" << std::endl;
    std::cout << "  -s <seed>          Random seed (default: 42)" << std::endl;
    std::cout << "  -c <convergence>   Output file for convergence data" << std::endl;
    std::cout << "  --random <cities>  Generate random TSP instance" << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    
    // Print CUDA device info
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    std::cout << "Using GPU: " << prop.name << std::endl;
    std::cout << "  Compute capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "  Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "  Multiprocessors: " << prop.multiProcessorCount << std::endl << std::endl;
    
    // Parse arguments
    std::string tsp_file;
    std::string convergence_file;
    int random_cities = 0;
    ACOParams params = get_default_params();
    
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-n" && i + 1 < argc) {
            params.num_ants = std::stoi(argv[++i]);
        } else if (arg == "-i" && i + 1 < argc) {
            params.max_iterations = std::stoi(argv[++i]);
        } else if (arg == "-a" && i + 1 < argc) {
            params.alpha = std::stod(argv[++i]);
        } else if (arg == "-b" && i + 1 < argc) {
            params.beta = std::stod(argv[++i]);
        } else if (arg == "-r" && i + 1 < argc) {
            params.rho = std::stod(argv[++i]);
        } else if (arg == "-s" && i + 1 < argc) {
            params.seed = static_cast<unsigned int>(std::stoi(argv[++i]));
        } else if (arg == "-c" && i + 1 < argc) {
            convergence_file = argv[++i];
        } else if (arg == "--random" && i + 1 < argc) {
            random_cities = std::stoi(argv[++i]);
        } else if (arg[0] != '-') {
            tsp_file = arg;
        }
    }
    
    // Load or generate TSP instance (heap allocation due to large size)
    TSPGraph* graph = new TSPGraph();
    
    if (random_cities > 0) {
        generate_random_tsp(graph, random_cities, 0.0, 1000.0, params.seed);
    } else if (!tsp_file.empty()) {
        if (parse_tsplib(tsp_file.c_str(), graph) != 0) {
            delete graph;
            return 1;
        }
    } else {
        std::cerr << "Error: No TSP file or --random specified" << std::endl;
        print_usage(argv[0]);
        delete graph;
        return 1;
    }
    
    std::cout << "=== ACO Parameters ===" << std::endl;
    std::cout << "Ants: " << params.num_ants << ", Iterations: " << params.max_iterations << std::endl;
    std::cout << "Alpha: " << std::fixed << std::setprecision(2) << params.alpha 
              << ", Beta: " << params.beta << ", Rho: " << params.rho << std::endl;
    std::cout << "Seed: " << params.seed << ", Elitist: " 
              << (params.use_elitist ? "yes" : "no") << std::endl << std::endl;
    
    // Run ACO
    ACOResult_CUDA result = run_aco_cuda(graph, &params);
    
    // Save convergence data
    if (!convergence_file.empty()) {
        save_convergence(convergence_file.c_str(), result.convergence, result.convergence_length);
        std::cout << "Convergence data saved to: " << convergence_file << std::endl;
    }
    
    if (result.convergence) free(result.convergence);
    delete graph;
    
    return 0;
}
