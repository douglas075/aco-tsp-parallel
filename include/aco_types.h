#ifndef ACO_TYPES_H
#define ACO_TYPES_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <ctime>
#include <chrono>

// ============================================================================
// Configuration Constants
// ============================================================================

constexpr int MAX_CITIES = 1000;
constexpr int MAX_ANTS = 1000;
constexpr int MAX_LINE_LENGTH = 256;

// ============================================================================
// ACO Parameters Structure
// ============================================================================

struct ACOParams {
    double alpha = 1.0;           // Pheromone influence factor
    double beta = 5.0;            // Heuristic (distance) influence factor
    double rho = 0.5;             // Evaporation rate (0 < rho < 1)
    double Q = 100.0;             // Pheromone deposit constant
    double tau_init = 1.0;        // Initial pheromone level
    double tau_min = 0.0001;      // Minimum pheromone (for MMAS)
    double tau_max = 10.0;        // Maximum pheromone (for MMAS)
    int num_ants = 50;            // Number of ants
    int max_iterations = 1000;    // Maximum iterations
    unsigned int seed = 42;       // Random seed for reproducibility
    bool use_elitist = true;      // Use elitist ant system
    int elitist_weight = 5;       // Weight for best ant in elitist system
};

// Default parameters
inline ACOParams get_default_params() {
    return ACOParams{};
}

// ============================================================================
// City and Graph Structures
// ============================================================================

struct City {
    int id = 0;
    double x = 0.0;
    double y = 0.0;
};

struct TSPGraph {
    int num_cities = 0;
    City cities[MAX_CITIES];
    double distance[MAX_CITIES][MAX_CITIES];
    double pheromone[MAX_CITIES][MAX_CITIES];
    double heuristic[MAX_CITIES][MAX_CITIES];  // eta = 1/distance
};

// ============================================================================
// Ant Structure
// ============================================================================

struct Ant {
    int tour[MAX_CITIES];       // Tour visited by this ant
    bool visited[MAX_CITIES];   // Visited cities mask
    int tour_length = 0;        // Number of cities visited
    double tour_cost = 0.0;     // Total tour cost (distance)
    int current_city = 0;       // Current position
};

// ============================================================================
// Solution and Result Structures
// ============================================================================

struct BestSolution {
    int best_tour[MAX_CITIES];
    double best_cost = DBL_MAX;
    int found_at_iteration = -1;
};

struct ACOResult {
    double total_time = 0.0;          // Total execution time (seconds)
    double construction_time = 0.0;   // Tour construction time
    double update_time = 0.0;         // Pheromone update time
    double best_cost = 0.0;           // Best solution cost
    int iterations = 0;               // Number of iterations run
    double convergence[10000];        // Best cost per iteration (for plotting)
    int convergence_length = 0;
};

// ============================================================================
// Dynamic TSP Event Structure
// ============================================================================

enum class DynamicEventType {
    ADD_CITY,
    REMOVE_CITY,
    CHANGE_DISTANCE,
    BLOCK_EDGE
};

struct DynamicEvent {
    int iteration = 0;              // When to apply the event
    DynamicEventType type = DynamicEventType::ADD_CITY;
    int city1 = 0;                  // Affected city or edge endpoint
    int city2 = 0;                  // Second edge endpoint (for edge events)
    double new_value = 0.0;         // New distance (for CHANGE_DISTANCE)
    double x = 0.0, y = 0.0;        // Coordinates (for ADD_CITY)
};

struct DynamicScenario {
    DynamicEvent events[1000];
    int num_events = 0;
};

// ============================================================================
// Utility Functions (replacing macros for type safety)
// ============================================================================

template<typename T>
inline T aco_min(T a, T b) { return (a < b) ? a : b; }

template<typename T>
inline T aco_max(T a, T b) { return (a > b) ? a : b; }

template<typename T>
inline T aco_clamp(T x, T lo, T hi) { return aco_min(aco_max(x, lo), hi); }

// ============================================================================
// Timer Utilities
// ============================================================================

inline double get_time() {
    using namespace std::chrono;
    auto now = high_resolution_clock::now();
    auto duration = now.time_since_epoch();
    return duration_cast<nanoseconds>(duration).count() * 1e-9;
}

#endif // ACO_TYPES_H
