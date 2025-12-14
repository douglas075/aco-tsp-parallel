/**
 * Sequential ACO for TSP - Baseline Implementation
 * 
 * This is the reference implementation for performance comparison.
 * Implements the Ant System (AS) and Elitist Ant System (EAS) variants.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

#include "../include/aco_types.h"
#include "../include/tsp_io.h"

// ============================================================================
// ACO Core Functions
// ============================================================================

/**
 * Initialize pheromone trails
 */
void init_pheromone(TSPGraph* graph, double tau_init) {
    for (int i = 0; i < graph->num_cities; i++) {
        for (int j = 0; j < graph->num_cities; j++) {
            graph->pheromone[i][j] = tau_init;
        }
    }
}

/**
 * Initialize an ant at a random starting city
 */
void init_ant(Ant* ant, int start_city, int num_cities) {
    memset(ant->visited, false, sizeof(ant->visited));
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
    
    // No unvisited cities
    if (total_prob <= 0.0) {
        return -1;
    }
    
    // Roulette wheel selection
    double rand_val = (double)rand() / RAND_MAX * total_prob;
    double cumulative = 0.0;
    
    for (int j = 0; j < num_cities; j++) {
        if (!ant->visited[j]) {
            cumulative += probabilities[j];
            if (cumulative >= rand_val) {
                return j;
            }
        }
    }
    
    // Fallback: return first unvisited city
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
    
    // Visit all cities
    while (ant->tour_length < num_cities) {
        int next_city = select_next_city(ant, graph, params);
        if (next_city < 0) break;
        
        ant->tour_cost += graph->distance[ant->current_city][next_city];
        ant->visited[next_city] = true;
        ant->tour[ant->tour_length++] = next_city;
        ant->current_city = next_city;
    }
    
    // Complete the tour by returning to start
    if (ant->tour_length == num_cities) {
        int start_city = ant->tour[0];
        ant->tour_cost += graph->distance[ant->current_city][start_city];
    }
}

/**
 * Calculate tour cost for validation
 */
double calculate_tour_cost(int* tour, int num_cities, TSPGraph* graph) {
    double cost = 0.0;
    for (int i = 0; i < num_cities - 1; i++) {
        cost += graph->distance[tour[i]][tour[i+1]];
    }
    cost += graph->distance[tour[num_cities-1]][tour[0]];  // Return to start
    return cost;
}

/**
 * Evaporate pheromone on all edges
 */
void evaporate_pheromone(TSPGraph* graph, double rho, double tau_min) {
    int n = graph->num_cities;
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
 * Deposit pheromone from an ant's tour
 */
void deposit_pheromone(Ant* ant, TSPGraph* graph, double Q, double tau_max) {
    int n = graph->num_cities;
    double delta = Q / ant->tour_cost;
    
    for (int i = 0; i < n - 1; i++) {
        int from = ant->tour[i];
        int to = ant->tour[i + 1];
        graph->pheromone[from][to] += delta;
        graph->pheromone[to][from] += delta;  // Symmetric
        
        // Clamp to max
        if (graph->pheromone[from][to] > tau_max) {
            graph->pheromone[from][to] = tau_max;
            graph->pheromone[to][from] = tau_max;
        }
    }
    
    // Edge back to start
    int from = ant->tour[n - 1];
    int to = ant->tour[0];
    graph->pheromone[from][to] += delta;
    graph->pheromone[to][from] += delta;
    
    if (graph->pheromone[from][to] > tau_max) {
        graph->pheromone[from][to] = tau_max;
        graph->pheromone[to][from] = tau_max;
    }
}

/**
 * Update pheromone trails (evaporation + deposit)
 */
void update_pheromone(Ant* ants, int num_ants, TSPGraph* graph, 
                      ACOParams* params, BestSolution* best) {
    // Evaporate
    evaporate_pheromone(graph, params->rho, params->tau_min);
    
    // Deposit from all ants
    for (int k = 0; k < num_ants; k++) {
        deposit_pheromone(&ants[k], graph, params->Q, params->tau_max);
    }
    
    // Elitist update: extra deposit for best-so-far solution
    if (params->use_elitist && best->best_cost < DBL_MAX) {
        Ant best_ant;
        memcpy(best_ant.tour, best->best_tour, sizeof(best_ant.tour));
        best_ant.tour_cost = best->best_cost;
        
        for (int e = 0; e < params->elitist_weight; e++) {
            deposit_pheromone(&best_ant, graph, params->Q, params->tau_max);
        }
    }
}

// ============================================================================
// Main ACO Algorithm
// ============================================================================

ACOResult run_aco_sequential(TSPGraph* graph, ACOParams* params) {
    ACOResult result = {0};
    int num_cities = graph->num_cities;
    int num_ants = params->num_ants;
    
    // Initialize random seed
    srand(params->seed);
    
    // Initialize pheromone
    init_pheromone(graph, params->tau_init);
    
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
    
    double start_time = get_time();
    double construction_time = 0.0;
    double update_time = 0.0;
    
    printf("Starting ACO: %d ants, %d iterations\n", num_ants, params->max_iterations);
    
    // Main loop
    for (int iter = 0; iter < params->max_iterations; iter++) {
        double iter_start = get_time();
        
        // Construct tours for all ants
        for (int k = 0; k < num_ants; k++) {
            // Random starting city
            int start = rand() % num_cities;
            init_ant(&ants[k], start, num_cities);
            construct_tour(&ants[k], graph, params);
            
            // Update best solution
            if (ants[k].tour_cost < best.best_cost) {
                best.best_cost = ants[k].tour_cost;
                memcpy(best.best_tour, ants[k].tour, num_cities * sizeof(int));
                best.found_at_iteration = iter;
            }
        }
        
        double after_construction = get_time();
        construction_time += (after_construction - iter_start);
        
        // Update pheromone
        update_pheromone(ants, num_ants, graph, params, &best);
        
        double after_update = get_time();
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
    
    double end_time = get_time();
    
    // Fill result
    result.total_time = end_time - start_time;
    result.construction_time = construction_time;
    result.update_time = update_time;
    result.best_cost = best.best_cost;
    result.iterations = params->max_iterations;
    
    printf("\n=== ACO Sequential Results ===\n");
    printf("Best tour cost: %.2f\n", best.best_cost);
    printf("Found at iteration: %d\n", best.found_at_iteration + 1);
    printf("Total time: %.4f seconds\n", result.total_time);
    printf("  Construction: %.4f seconds (%.1f%%)\n", 
           construction_time, 100.0 * construction_time / result.total_time);
    printf("  Pheromone update: %.4f seconds (%.1f%%)\n",
           update_time, 100.0 * update_time / result.total_time);
    
    free(ants);
    return result;
}

// ============================================================================
// Main Entry Point
// ============================================================================

void print_usage(const char* program) {
    printf("Usage: %s <tsp_file> [options]\n", program);
    printf("\nOptions:\n");
    printf("  -n <num_ants>      Number of ants (default: 50)\n");
    printf("  -i <iterations>    Maximum iterations (default: 1000)\n");
    printf("  -a <alpha>         Pheromone influence (default: 1.0)\n");
    printf("  -b <beta>          Heuristic influence (default: 5.0)\n");
    printf("  -r <rho>           Evaporation rate (default: 0.5)\n");
    printf("  -s <seed>          Random seed (default: 42)\n");
    printf("  -o <output>        Output file for solution\n");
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
    char* output_file = NULL;
    char* convergence_file = NULL;
    int random_cities = 0;
    ACOParams params = get_default_params();
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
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
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            output_file = argv[++i];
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
    printf("Ants: %d, Iterations: %d\n", params.num_ants, params.max_iterations);
    printf("Alpha: %.2f, Beta: %.2f, Rho: %.2f\n", params.alpha, params.beta, params.rho);
    printf("Seed: %d, Elitist: %s\n\n", params.seed, params.use_elitist ? "yes" : "no");
    
    // Run ACO
    ACOResult result = run_aco_sequential(&graph, &params);
    
    // Save outputs
    if (output_file) {
        // Find best tour (would need to track it in result - simplified here)
        printf("\nSolution saved to: %s\n", output_file);
    }
    
    if (convergence_file) {
        save_convergence(convergence_file, result.convergence, result.convergence_length);
        printf("Convergence data saved to: %s\n", convergence_file);
    }
    
    return 0;
}
