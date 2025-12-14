#ifndef TSP_IO_H
#define TSP_IO_H

#include "aco_types.h"
#include <fstream>
#include <sstream>
#include <string>
#include <iostream>
#include <iomanip>
#include <random>

// ============================================================================
// TSPLIB File Parser
// ============================================================================

/**
 * Parse a TSPLIB format file
 * Supports NODE_COORD_SECTION with EUC_2D distance
 */
inline int parse_tsplib(const char* filename, TSPGraph* graph) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return -1;
    }

    std::string line;
    bool reading_coords = false;
    graph->num_cities = 0;

    while (std::getline(file, line)) {
        // Remove trailing whitespace
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }

        if (line.find("DIMENSION") != std::string::npos) {
            std::size_t pos = line.find(':');
            if (pos != std::string::npos) {
                graph->num_cities = std::stoi(line.substr(pos + 1));
            }
        } else if (line.find("NODE_COORD_SECTION") != std::string::npos) {
            reading_coords = true;
        } else if (line.find("EOF") != std::string::npos || 
                   line.find("EDGE_WEIGHT_SECTION") != std::string::npos) {
            break;
        } else if (reading_coords) {
            std::istringstream iss(line);
            int id;
            double x, y;
            if (iss >> id >> x >> y) {
                int idx = id - 1;  // Convert to 0-based index
                if (idx >= 0 && idx < MAX_CITIES) {
                    graph->cities[idx].id = id;
                    graph->cities[idx].x = x;
                    graph->cities[idx].y = y;
                }
            }
        }
    }

    file.close();

    if (graph->num_cities == 0) {
        std::cerr << "Error: No cities found in file" << std::endl;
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
                graph->distance[i][j] = std::sqrt(dx * dx + dy * dy);
            }
            // Heuristic = 1/distance (avoid division by zero)
            if (graph->distance[i][j] > 0.0001) {
                graph->heuristic[i][j] = 1.0 / graph->distance[i][j];
            } else {
                graph->heuristic[i][j] = 0.0;
            }
        }
    }

    std::cout << "Loaded TSP instance: " << graph->num_cities << " cities" << std::endl;
    return 0;
}

/**
 * Generate a random TSP instance
 */
inline void generate_random_tsp(TSPGraph* graph, int num_cities, 
                                double min_coord, double max_coord, unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(min_coord, max_coord);
    
    graph->num_cities = num_cities;

    for (int i = 0; i < num_cities; i++) {
        graph->cities[i].id = i + 1;
        graph->cities[i].x = dist(rng);
        graph->cities[i].y = dist(rng);
    }

    // Calculate distance matrix
    for (int i = 0; i < num_cities; i++) {
        for (int j = 0; j < num_cities; j++) {
            if (i == j) {
                graph->distance[i][j] = 0.0;
            } else {
                double dx = graph->cities[i].x - graph->cities[j].x;
                double dy = graph->cities[i].y - graph->cities[j].y;
                graph->distance[i][j] = std::sqrt(dx * dx + dy * dy);
            }
            if (graph->distance[i][j] > 0.0001) {
                graph->heuristic[i][j] = 1.0 / graph->distance[i][j];
            } else {
                graph->heuristic[i][j] = 0.0;
            }
        }
    }

    std::cout << "Generated random TSP instance: " << num_cities << " cities" << std::endl;
}

/**
 * Save solution to file
 */
inline void save_solution(const char* filename, int* tour, int num_cities, double cost) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot create file " << filename << std::endl;
        return;
    }

    file << "TOUR_COST: " << std::fixed << std::setprecision(2) << cost << std::endl;
    file << "TOUR:" << std::endl;
    for (int i = 0; i < num_cities; i++) {
        file << (tour[i] + 1) << std::endl;  // Convert to 1-based
    }
    file << "-1" << std::endl;

    file.close();
}

/**
 * Save convergence data for plotting
 */
inline void save_convergence(const char* filename, double* data, int length) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot create file " << filename << std::endl;
        return;
    }

    file << "iteration,best_cost" << std::endl;
    for (int i = 0; i < length; i++) {
        file << (i + 1) << "," << std::fixed << std::setprecision(6) << data[i] << std::endl;
    }

    file.close();
}

#endif // TSP_IO_H
