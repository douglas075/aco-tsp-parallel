#ifndef ACO_TYPES_H
#define ACO_TYPES_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <stdbool.h>

// ============================================================================
// Configuration Constants
// ============================================================================

#define MAX_CITIES 1000
#define MAX_ANTS 1000
#define MAX_LINE_LENGTH 256

// ============================================================================
// ACO Parameters Structure
// ============================================================================

typedef struct {
    double alpha;           // Pheromone influence factor
    double beta;            // Heuristic (distance) influence factor
    double rho;             // Evaporation rate (0 < rho < 1)
    double Q;               // Pheromone deposit constant
    double tau_init;        // Initial pheromone level
    double tau_min;         // Minimum pheromone (for MMAS)
    double tau_max;         // Maximum pheromone (for MMAS)
    int num_ants;           // Number of ants
    int max_iterations;     // Maximum iterations
    int seed;               // Random seed for reproducibility
    bool use_elitist;       // Use elitist ant system
    int elitist_weight;     // Weight for best ant in elitist system
} ACOParams;

// Default parameters
static inline ACOParams get_default_params() {
    ACOParams params = {
        .alpha = 1.0,
        .beta = 5.0,
        .rho = 0.5,
        .Q = 100.0,
        .tau_init = 1.0,
        .tau_min = 0.0001,
        .tau_max = 10.0,
        .num_ants = 50,
        .max_iterations = 1000,
        .seed = 42,
        .use_elitist = true,
        .elitist_weight = 5
    };
    return params;
}

// ============================================================================
// City and Graph Structures
// ============================================================================

typedef struct {
    int id;
    double x;
    double y;
} City;

typedef struct {
    int num_cities;
    City cities[MAX_CITIES];
    double distance[MAX_CITIES][MAX_CITIES];
    double pheromone[MAX_CITIES][MAX_CITIES];
    double heuristic[MAX_CITIES][MAX_CITIES];  // eta = 1/distance
} TSPGraph;

// ============================================================================
// Ant Structure
// ============================================================================

typedef struct {
    int tour[MAX_CITIES];       // Tour visited by this ant
    bool visited[MAX_CITIES];   // Visited cities mask
    int tour_length;            // Number of cities visited
    double tour_cost;           // Total tour cost (distance)
    int current_city;           // Current position
} Ant;

// ============================================================================
// Solution and Result Structures
// ============================================================================

typedef struct {
    int best_tour[MAX_CITIES];
    double best_cost;
    int found_at_iteration;
} BestSolution;

typedef struct {
    double total_time;          // Total execution time (seconds)
    double construction_time;   // Tour construction time
    double update_time;         // Pheromone update time
    double best_cost;           // Best solution cost
    int iterations;             // Number of iterations run
    double convergence[10000];  // Best cost per iteration (for plotting)
    int convergence_length;
} ACOResult;

// ============================================================================
// Dynamic TSP Event Structure
// ============================================================================

typedef enum {
    EVENT_ADD_CITY,
    EVENT_REMOVE_CITY,
    EVENT_CHANGE_DISTANCE,
    EVENT_BLOCK_EDGE
} DynamicEventType;

typedef struct {
    int iteration;              // When to apply the event
    DynamicEventType type;
    int city1;                  // Affected city or edge endpoint
    int city2;                  // Second edge endpoint (for edge events)
    double new_value;           // New distance (for CHANGE_DISTANCE)
    double x, y;                // Coordinates (for ADD_CITY)
} DynamicEvent;

typedef struct {
    DynamicEvent events[1000];
    int num_events;
} DynamicScenario;

// ============================================================================
// Utility Macros
// ============================================================================

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define CLAMP(x, lo, hi) MIN(MAX(x, lo), hi)

// ============================================================================
// Timer Utilities
// ============================================================================

#ifdef _WIN32
#include <windows.h>
static inline double get_time() {
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / freq.QuadPart;
}
#else
#include <sys/time.h>
static inline double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}
#endif

#endif // ACO_TYPES_H
