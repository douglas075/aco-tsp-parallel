/**
 * OpenMP Parallel ACO for TSP
 * 
 * Parallelization strategies:
 * 1. Ant-level: Each ant constructs tour in parallel
 * 2. Pheromone update: Matrix updates parallelized
 * 3. Reduction for finding best solution
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <omp.h>

#include "../../include/aco_types.h"
#include "../../include/tsp_io.h"

// ============================================================================
// Thread-local random number generation
// ============================================================================

// Use thread-local seed for parallel RNG
static unsigned int* thread_seeds = NULL;

void init_thread_seeds(int num_threads, int base_seed) {
    thread_seeds = (unsigned int*)malloc(num_threads * sizeof(unsigned int));
    for (int i = 0; i < num_threads; i++) {
        thread_seeds[i] = base_seed + i * 1000;
    }
}

void free_thread_seeds() {
    if (thread_seeds) {
        free(thread_seeds);
        thread_seeds = NULL;
    }
}

static inline double thread_rand() {
    int tid = omp_get_thread_num();
    return (double)rand_r(&thread_seeds[tid]) / RAND_MAX;
}

static inline int thread_rand_int(int max) {
    int tid = omp_get_thread_num();
    return rand_r(&thread_seeds[tid]) % max;
}

// ============================================================================
// ACO Core Functions (OpenMP parallelized)
// ============================================================================

/**
 * Initialize pheromone trails (parallel)
 */
void init_pheromone_omp(TSPGraph* graph, double tau_init) {
    int n = graph->num_cities;
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            graph->pheromone[i][j] = tau_init;
        }
    }
}

/**
 * Initialize an ant at a starting city
 */
void init_ant(Ant* ant, int start_city, int num_cities) {
    memset(ant->visited, false, num_cities * sizeof(bool));
    ant->tour_length = 0;
    ant->tour_cost = 0.0;
    ant->current_city = start_city;
    ant->tour[ant->tour_length++] = start_city;
    ant->visited[start_city] = true;
}

/**
 * Select next city for an ant using roulette wheel selection
 */
int select_next_city(Ant* ant, TSPGraph* graph, ACOParams* params) {
    int current = ant->current_city;
    int num_cities = graph->num_cities;
    
    // Calculate selection probabilities
    double probabilities[MAX_CITIES];
    double total_prob = 0.0;
    
    for (int j = 0; j < num_cities; j++) {
        if (!ant->visited[j]) {
            double tau = graph->pheromone[current][j];
            double eta = graph->heuristic[current][j];
            probabilities[j] = pow(tau, params->alpha) * pow(eta, params->beta);
            total_prob += probabilities[j];
        } else {
            probabilities[j] = 0.0;
        }
    }
    
    if (total_prob <= 0.0) {
        return -1;
    }
    
    // Roulette wheel selection
    double rand_val = thread_rand() * total_prob;
    double cumulative = 0.0;
    
    for (int j = 0; j < num_cities; j++) {
        if (!ant->visited[j]) {
            cumulative += probabilities[j];
            if (cumulative >= rand_val) {
                return j;
            }
        }
    }
    
    // Fallback
    for (int j = 0; j < num_cities; j++) {
        if (!ant->visited[j]) {
            return j;
        }
    }
    
    return -1;
}

/**
 * Construct a complete tour for an ant
 */
void construct_tour(Ant* ant, TSPGraph* graph, ACOParams* params) {
    int num_cities = graph->num_cities;
    
    while (ant->tour_length < num_cities) {
        int next_city = select_next_city(ant, graph, params);
        if (next_city < 0) break;
        
        ant->tour_cost += graph->distance[ant->current_city][next_city];
        ant->visited[next_city] = true;
        ant->tour[ant->tour_length++] = next_city;
        ant->current_city = next_city;
    }
    
    // Complete the tour
    if (ant->tour_length == num_cities) {
        int start_city = ant->tour[0];
        ant->tour_cost += graph->distance[ant->current_city][start_city];
    }
}

/**
 * Evaporate pheromone (parallel)
 */
void evaporate_pheromone_omp(TSPGraph* graph, double rho, double tau_min) {
    int n = graph->num_cities;
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            graph->pheromone[i][j] *= (1.0 - rho);
            if (graph->pheromone[i][j] < tau_min) {
                graph->pheromone[i][j] = tau_min;
            }
        }
    }
}

/**
 * Deposit pheromone from an ant's tour (needs atomic for thread safety)
 */
void deposit_pheromone_atomic(Ant* ant, TSPGraph* graph, double Q, double tau_max) {
    int n = graph->num_cities;
    double delta = Q / ant->tour_cost;
    
    for (int i = 0; i < n - 1; i++) {
        int from = ant->tour[i];
        int to = ant->tour[i + 1];
        
        #pragma omp atomic
        graph->pheromone[from][to] += delta;
        #pragma omp atomic
        graph->pheromone[to][from] += delta;
    }
    
    // Edge back to start
    int from = ant->tour[n - 1];
    int to = ant->tour[0];
    
    #pragma omp atomic
    graph->pheromone[from][to] += delta;
    #pragma omp atomic
    graph->pheromone[to][from] += delta;
}

/**
 * Alternative: Compute delta matrix per ant, then reduce
 * More efficient for larger problem sizes
 */
void update_pheromone_omp(Ant* ants, int num_ants, TSPGraph* graph, 
                          ACOParams* params, BestSolution* best) {
    int n = graph->num_cities;
    
    // Evaporate
    evaporate_pheromone_omp(graph, params->rho, params->tau_min);
    
    // Deposit from all ants (parallel with atomic updates)
    #pragma omp parallel for
    for (int k = 0; k < num_ants; k++) {
        deposit_pheromone_atomic(&ants[k], graph, params->Q, params->tau_max);
    }
    
    // Elitist update (single-threaded, small overhead)
    if (params->use_elitist && best->best_cost < DBL_MAX) {
        Ant best_ant;
        memcpy(best_ant.tour, best->best_tour, n * sizeof(int));
        best_ant.tour_cost = best->best_cost;
        
        double delta = params->Q / best_ant.tour_cost;
        
        for (int e = 0; e < params->elitist_weight; e++) {
            for (int i = 0; i < n - 1; i++) {
                int from = best_ant.tour[i];
                int to = best_ant.tour[i + 1];
                graph->pheromone[from][to] += delta;
                graph->pheromone[to][from] += delta;
            }
            int from = best_ant.tour[n - 1];
            int to = best_ant.tour[0];
            graph->pheromone[from][to] += delta;
            graph->pheromone[to][from] += delta;
        }
    }
    
    // Clamp pheromone values (parallel)
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (graph->pheromone[i][j] > params->tau_max) {
                graph->pheromone[i][j] = params->tau_max;
            }
        }
    }
}

// ============================================================================
// Main ACO Algorithm (OpenMP)
// ============================================================================

ACOResult run_aco_openmp(TSPGraph* graph, ACOParams* params, int num_threads) {
    ACOResult result = {0};
    int num_cities = graph->num_cities;
    int num_ants = params->num_ants;
    
    // Set number of threads
    omp_set_num_threads(num_threads);
    printf("Using %d OpenMP threads\n", num_threads);
    
    // Initialize thread-local RNG seeds
    init_thread_seeds(num_threads, params->seed);
    
    // Initialize pheromone
    init_pheromone_omp(graph, params->tau_init);
    
    // Best solution tracking
    BestSolution best = {
        .best_cost = DBL_MAX,
        .found_at_iteration = -1
    };
    
    // Allocate ants
    Ant* ants = (Ant*)malloc(num_ants * sizeof(Ant));
    if (!ants) {
        fprintf(stderr, "Error: Failed to allocate memory for ants\n");
        return result;
    }
    
    double start_time = omp_get_wtime();
    double construction_time = 0.0;
    double update_time = 0.0;
    
    printf("Starting OpenMP ACO: %d ants, %d iterations\n", num_ants, params->max_iterations);
    
    // Main loop
    for (int iter = 0; iter < params->max_iterations; iter++) {
        double iter_start = omp_get_wtime();
        
        // Construct tours for all ants (PARALLEL)
        #pragma omp parallel for schedule(dynamic)
        for (int k = 0; k < num_ants; k++) {
            // Random starting city (thread-safe)
            int start = thread_rand_int(num_cities);
            init_ant(&ants[k], start, num_cities);
            construct_tour(&ants[k], graph, params);
        }
        
        // Find best ant in this iteration (reduction)
        int best_ant_idx = 0;
        double best_iter_cost = ants[0].tour_cost;
        
        #pragma omp parallel
        {
            int local_best_idx = 0;
            double local_best_cost = ants[0].tour_cost;
            
            #pragma omp for nowait
            for (int k = 1; k < num_ants; k++) {
                if (ants[k].tour_cost < local_best_cost) {
                    local_best_cost = ants[k].tour_cost;
                    local_best_idx = k;
                }
            }
            
            #pragma omp critical
            {
                if (local_best_cost < best_iter_cost) {
                    best_iter_cost = local_best_cost;
                    best_ant_idx = local_best_idx;
                }
            }
        }
        
        // Update global best
        if (best_iter_cost < best.best_cost) {
            best.best_cost = best_iter_cost;
            memcpy(best.best_tour, ants[best_ant_idx].tour, num_cities * sizeof(int));
            best.found_at_iteration = iter;
        }
        
        double after_construction = omp_get_wtime();
        construction_time += (after_construction - iter_start);
        
        // Update pheromone (PARALLEL)
        update_pheromone_omp(ants, num_ants, graph, params, &best);
        
        double after_update = omp_get_wtime();
        update_time += (after_update - after_construction);
        
        // Record convergence data
        if (iter < 10000) {
            result.convergence[iter] = best.best_cost;
            result.convergence_length = iter + 1;
        }
        
        // Progress report
        if ((iter + 1) % 100 == 0 || iter == 0) {
            printf("  Iteration %4d: Best = %.2f\n", iter + 1, best.best_cost);
        }
    }
    
    double end_time = omp_get_wtime();
    
    // Fill result
    result.total_time = end_time - start_time;
    result.construction_time = construction_time;
    result.update_time = update_time;
    result.best_cost = best.best_cost;
    result.iterations = params->max_iterations;
    
    printf("\n=== ACO OpenMP Results ===\n");
    printf("Best tour cost: %.2f\n", best.best_cost);
    printf("Found at iteration: %d\n", best.found_at_iteration + 1);
    printf("Total time: %.4f seconds\n", result.total_time);
    printf("  Construction: %.4f seconds (%.1f%%)\n", 
           construction_time, 100.0 * construction_time / result.total_time);
    printf("  Pheromone update: %.4f seconds (%.1f%%)\n",
           update_time, 100.0 * update_time / result.total_time);
    
    free(ants);
    free_thread_seeds();
    return result;
}

// ============================================================================
// Main Entry Point
// ============================================================================

void print_usage(const char* program) {
    printf("Usage: %s <tsp_file> [options]\n", program);
    printf("\nOptions:\n");
    printf("  -t <threads>       Number of OpenMP threads (default: all cores)\n");
    printf("  -n <num_ants>      Number of ants (default: 50)\n");
    printf("  -i <iterations>    Maximum iterations (default: 1000)\n");
    printf("  -a <alpha>         Pheromone influence (default: 1.0)\n");
    printf("  -b <beta>          Heuristic influence (default: 5.0)\n");
    printf("  -r <rho>           Evaporation rate (default: 0.5)\n");
    printf("  -s <seed>          Random seed (default: 42)\n");
    printf("  -c <convergence>   Output file for convergence data\n");
    printf("  --random <cities>  Generate random TSP instance\n");
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    
    // Parse arguments
    char* tsp_file = NULL;
    char* convergence_file = NULL;
    int random_cities = 0;
    int num_threads = omp_get_max_threads();
    ACOParams params = get_default_params();
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            num_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            params.num_ants = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            params.max_iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-a") == 0 && i + 1 < argc) {
            params.alpha = atof(argv[++i]);
        } else if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            params.beta = atof(argv[++i]);
        } else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) {
            params.rho = atof(argv[++i]);
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            params.seed = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            convergence_file = argv[++i];
        } else if (strcmp(argv[i], "--random") == 0 && i + 1 < argc) {
            random_cities = atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            tsp_file = argv[i];
        }
    }
    
    // Load or generate TSP instance
    TSPGraph graph;
    
    if (random_cities > 0) {
        generate_random_tsp(&graph, random_cities, 0.0, 1000.0, params.seed);
    } else if (tsp_file) {
        if (parse_tsplib(tsp_file, &graph) != 0) {
            return 1;
        }
    } else {
        fprintf(stderr, "Error: No TSP file or --random specified\n");
        print_usage(argv[0]);
        return 1;
    }
    
    printf("\n=== ACO Parameters ===\n");
    printf("Threads: %d\n", num_threads);
    printf("Ants: %d, Iterations: %d\n", params.num_ants, params.max_iterations);
    printf("Alpha: %.2f, Beta: %.2f, Rho: %.2f\n", params.alpha, params.beta, params.rho);
    printf("Seed: %d, Elitist: %s\n\n", params.seed, params.use_elitist ? "yes" : "no");
    
    // Run ACO
    ACOResult result = run_aco_openmp(&graph, &params, num_threads);
    
    // Save convergence data
    if (convergence_file) {
        save_convergence(convergence_file, result.convergence, result.convergence_length);
        printf("Convergence data saved to: %s\n", convergence_file);
    }
    
    return 0;
}
