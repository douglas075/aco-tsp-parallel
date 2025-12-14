#ifndef TSP_IO_H
#define TSP_IO_H

#include "aco_types.h"

// ============================================================================
// TSPLIB File Parser
// ============================================================================

/**
 * Parse a TSPLIB format file
 * Supports NODE_COORD_SECTION with EUC_2D distance
 */
static inline int parse_tsplib(const char* filename, TSPGraph* graph) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        fprintf(stderr, "Error: Cannot open file %s\n", filename);
        return -1;
    }

    char line[MAX_LINE_LENGTH];
    bool reading_coords = false;
    graph->num_cities = 0;

    while (fgets(line, sizeof(line), file)) {
        // Remove newline
        line[strcspn(line, "\n\r")] = 0;

        if (strstr(line, "DIMENSION")) {
            sscanf(line, "DIMENSION : %d", &graph->num_cities);
            if (graph->num_cities == 0) {
                sscanf(line, "DIMENSION: %d", &graph->num_cities);
            }
        } else if (strstr(line, "NODE_COORD_SECTION")) {
            reading_coords = true;
        } else if (strstr(line, "EOF") || strstr(line, "EDGE_WEIGHT_SECTION")) {
            break;
        } else if (reading_coords) {
            int id;
            double x, y;
            if (sscanf(line, "%d %lf %lf", &id, &x, &y) == 3) {
                int idx = id - 1;  // Convert to 0-based index
                if (idx >= 0 && idx < MAX_CITIES) {
                    graph->cities[idx].id = id;
                    graph->cities[idx].x = x;
                    graph->cities[idx].y = y;
                }
            }
        }
    }

    fclose(file);

    if (graph->num_cities == 0) {
        fprintf(stderr, "Error: No cities found in file\n");
        return -1;
    }

    // Calculate distance matrix
    for (int i = 0; i < graph->num_cities; i++) {
        for (int j = 0; j < graph->num_cities; j++) {
            if (i == j) {
                graph->distance[i][j] = 0.0;
            } else {
                double dx = graph->cities[i].x - graph->cities[j].x;
                double dy = graph->cities[i].y - graph->cities[j].y;
                graph->distance[i][j] = sqrt(dx * dx + dy * dy);
            }
            // Heuristic = 1/distance (avoid division by zero)
            if (graph->distance[i][j] > 0.0001) {
                graph->heuristic[i][j] = 1.0 / graph->distance[i][j];
            } else {
                graph->heuristic[i][j] = 0.0;
            }
        }
    }

    printf("Loaded TSP instance: %d cities\n", graph->num_cities);
    return 0;
}

/**
 * Generate a random TSP instance
 */
static inline void generate_random_tsp(TSPGraph* graph, int num_cities, 
                                        double min_coord, double max_coord, int seed) {
    srand(seed);
    graph->num_cities = num_cities;

    for (int i = 0; i < num_cities; i++) {
        graph->cities[i].id = i + 1;
        graph->cities[i].x = min_coord + (double)rand() / RAND_MAX * (max_coord - min_coord);
        graph->cities[i].y = min_coord + (double)rand() / RAND_MAX * (max_coord - min_coord);
    }

    // Calculate distance matrix
    for (int i = 0; i < num_cities; i++) {
        for (int j = 0; j < num_cities; j++) {
            if (i == j) {
                graph->distance[i][j] = 0.0;
            } else {
                double dx = graph->cities[i].x - graph->cities[j].x;
                double dy = graph->cities[i].y - graph->cities[j].y;
                graph->distance[i][j] = sqrt(dx * dx + dy * dy);
            }
            if (graph->distance[i][j] > 0.0001) {
                graph->heuristic[i][j] = 1.0 / graph->distance[i][j];
            } else {
                graph->heuristic[i][j] = 0.0;
            }
        }
    }

    printf("Generated random TSP instance: %d cities\n", num_cities);
}

/**
 * Save solution to file
 */
static inline void save_solution(const char* filename, int* tour, int num_cities, double cost) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        fprintf(stderr, "Error: Cannot create file %s\n", filename);
        return;
    }

    fprintf(file, "TOUR_COST: %.2f\n", cost);
    fprintf(file, "TOUR:\n");
    for (int i = 0; i < num_cities; i++) {
        fprintf(file, "%d\n", tour[i] + 1);  // Convert to 1-based
    }
    fprintf(file, "-1\n");

    fclose(file);
}

/**
 * Save convergence data for plotting
 */
static inline void save_convergence(const char* filename, double* data, int length) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        fprintf(stderr, "Error: Cannot create file %s\n", filename);
        return;
    }

    fprintf(file, "iteration,best_cost\n");
    for (int i = 0; i < length; i++) {
        fprintf(file, "%d,%.6f\n", i + 1, data[i]);
    }

    fclose(file);
}

#endif // TSP_IO_H
