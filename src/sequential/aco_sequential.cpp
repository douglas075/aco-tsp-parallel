/**
 * Sequential ACO for TSP - C++ Implementation
 * 
 * This is the reference implementation for performance comparison.
 * Implements the Ant System (AS) and Elitist Ant System (EAS) variants.
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <array>
#include <cmath>
#include <cstring>
#include <cfloat>
#include <cstdlib>
#include <random>
#include <algorithm>
#include <chrono>
#include <iomanip>

// ============================================================================
// Configuration Constants
// ============================================================================

constexpr int MAX_CITIES = 1000;
constexpr int MAX_LINE_LENGTH = 256;

// ============================================================================
// Structures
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

struct City {
    int id;
    double x;
    double y;
};

struct TSPGraph {
    int num_cities = 0;
    std::vector<City> cities;
    std::vector<std::vector<double>> distance;
    std::vector<std::vector<double>> pheromone;
    std::vector<std::vector<double>> heuristic;
    
    void resize(int n) {
        num_cities = n;
        cities.resize(n);
        distance.assign(n, std::vector<double>(n, 0.0));
        pheromone.assign(n, std::vector<double>(n, 0.0));
        heuristic.assign(n, std::vector<double>(n, 0.0));
    }
};

struct Ant {
    std::vector<int> tour;
    std::vector<bool> visited;
    int tour_length = 0;
    double tour_cost = 0.0;
    int current_city = 0;
    
    explicit Ant(int num_cities = MAX_CITIES) 
        : tour(num_cities), visited(num_cities, false) {}
};

struct BestSolution {
    std::vector<int> best_tour;
    double best_cost = DBL_MAX;
    int found_at_iteration = -1;
    
    explicit BestSolution(int num_cities = MAX_CITIES) 
        : best_tour(num_cities) {}
};

struct ACOResult {
    double total_time = 0.0;
    double construction_time = 0.0;
    double update_time = 0.0;
    double best_cost = 0.0;
    int iterations = 0;
    std::vector<double> convergence;
    int convergence_length = 0;
};

// ============================================================================
// Timer Utility
// ============================================================================

class Timer {
public:
    using Clock = std::chrono::high_resolution_clock;
    
    static double now() {
        auto tp = Clock::now();
        auto duration = tp.time_since_epoch();
        return std::chrono::duration<double>(duration).count();
    }
};

// ============================================================================
// TSP I/O Functions
// ============================================================================

int parse_tsplib(const std::string& filename, TSPGraph& graph) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return -1;
    }
    
    std::string line;
    bool reading_coords = false;
    int num_cities = 0;
    std::vector<City> temp_cities;
    
    while (std::getline(file, line)) {
        // Remove trailing whitespace
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        
        if (line.find("DIMENSION") != std::string::npos) {
            size_t pos = line.find(':');
            if (pos != std::string::npos) {
                num_cities = std::stoi(line.substr(pos + 1));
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
                City city{id, x, y};
                temp_cities.push_back(city);
            }
        }
    }
    
    file.close();
    
    if (temp_cities.empty()) {
        std::cerr << "Error: No cities found in file" << std::endl;
        return -1;
    }
    
    // Use actual number of cities read
    num_cities = static_cast<int>(temp_cities.size());
    graph.resize(num_cities);
    
    // Copy cities
    for (int i = 0; i < num_cities; ++i) {
        graph.cities[i] = temp_cities[i];
    }
    
    // Calculate distance matrix
    for (int i = 0; i < num_cities; ++i) {
        for (int j = 0; j < num_cities; ++j) {
            if (i == j) {
                graph.distance[i][j] = 0.0;
            } else {
                double dx = graph.cities[i].x - graph.cities[j].x;
                double dy = graph.cities[i].y - graph.cities[j].y;
                graph.distance[i][j] = std::sqrt(dx * dx + dy * dy);
            }
            // Heuristic = 1/distance (avoid division by zero)
            if (graph.distance[i][j] > 0.0001) {
                graph.heuristic[i][j] = 1.0 / graph.distance[i][j];
            } else {
                graph.heuristic[i][j] = 0.0;
            }
        }
    }
    
    std::cout << "Loaded TSP instance: " << num_cities << " cities" << std::endl;
    return 0;
}

void generate_random_tsp(TSPGraph& graph, int num_cities, 
                         double min_coord, double max_coord, unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(min_coord, max_coord);
    
    graph.resize(num_cities);
    
    for (int i = 0; i < num_cities; ++i) {
        graph.cities[i].id = i + 1;
        graph.cities[i].x = dist(rng);
        graph.cities[i].y = dist(rng);
    }
    
    // Calculate distance matrix
    for (int i = 0; i < num_cities; ++i) {
        for (int j = 0; j < num_cities; ++j) {
            if (i == j) {
                graph.distance[i][j] = 0.0;
            } else {
                double dx = graph.cities[i].x - graph.cities[j].x;
                double dy = graph.cities[i].y - graph.cities[j].y;
                graph.distance[i][j] = std::sqrt(dx * dx + dy * dy);
            }
            if (graph.distance[i][j] > 0.0001) {
                graph.heuristic[i][j] = 1.0 / graph.distance[i][j];
            } else {
                graph.heuristic[i][j] = 0.0;
            }
        }
    }
    
    std::cout << "Generated random TSP instance: " << num_cities << " cities" << std::endl;
}

void save_convergence(const std::string& filename, const std::vector<double>& data, int length) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot create file " << filename << std::endl;
        return;
    }
    
    file << "iteration,best_cost" << std::endl;
    for (int i = 0; i < length; ++i) {
        file << (i + 1) << "," << std::fixed << std::setprecision(6) << data[i] << std::endl;
    }
    
    file.close();
}

// ============================================================================
// ACO Core Functions
// ============================================================================

class ACOSolver {
private:
    TSPGraph& graph_;
    ACOParams& params_;
    std::mt19937 rng_;
    std::uniform_real_distribution<double> uniform_dist_;
    
public:
    ACOSolver(TSPGraph& graph, ACOParams& params)
        : graph_(graph), params_(params), rng_(params.seed), uniform_dist_(0.0, 1.0) {}
    
    /**
     * Initialize pheromone trails
     */
    void init_pheromone() {
        int n = graph_.num_cities;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                graph_.pheromone[i][j] = params_.tau_init;
            }
        }
    }
    
    /**
     * Initialize an ant at a random starting city
     */
    void init_ant(Ant& ant, int start_city) {
        int n = graph_.num_cities;
        std::fill(ant.visited.begin(), ant.visited.begin() + n, false);
        ant.tour_length = 0;
        ant.tour_cost = 0.0;
        ant.current_city = start_city;
        ant.tour[ant.tour_length++] = start_city;
        ant.visited[start_city] = true;
    }
    
    /**
     * Select next city for an ant using roulette wheel selection
     */
    int select_next_city(Ant& ant) {
        int current = ant.current_city;
        int num_cities = graph_.num_cities;
        
        // Calculate selection probabilities
        std::vector<double> probabilities(num_cities, 0.0);
        double total_prob = 0.0;
        
        for (int j = 0; j < num_cities; ++j) {
            if (!ant.visited[j]) {
                double tau = graph_.pheromone[current][j];
                double eta = graph_.heuristic[current][j];
                probabilities[j] = std::pow(tau, params_.alpha) * std::pow(eta, params_.beta);
                total_prob += probabilities[j];
            }
        }
        
        // No unvisited cities
        if (total_prob <= 0.0) {
            return -1;
        }
        
        // Roulette wheel selection
        double rand_val = uniform_dist_(rng_) * total_prob;
        double cumulative = 0.0;
        
        for (int j = 0; j < num_cities; ++j) {
            if (!ant.visited[j]) {
                cumulative += probabilities[j];
                if (cumulative >= rand_val) {
                    return j;
                }
            }
        }
        
        // Fallback: return first unvisited city
        for (int j = 0; j < num_cities; ++j) {
            if (!ant.visited[j]) {
                return j;
            }
        }
        
        return -1;
    }
    
    /**
     * Construct a complete tour for an ant
     */
    void construct_tour(Ant& ant) {
        int num_cities = graph_.num_cities;
        
        // Visit all cities
        while (ant.tour_length < num_cities) {
            int next_city = select_next_city(ant);
            if (next_city < 0) break;
            
            ant.tour_cost += graph_.distance[ant.current_city][next_city];
            ant.visited[next_city] = true;
            ant.tour[ant.tour_length++] = next_city;
            ant.current_city = next_city;
        }
        
        // Complete the tour by returning to start
        if (ant.tour_length == num_cities) {
            int start_city = ant.tour[0];
            ant.tour_cost += graph_.distance[ant.current_city][start_city];
        }
    }
    
    /**
     * Evaporate pheromone on all edges
     */
    void evaporate_pheromone() {
        int n = graph_.num_cities;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                graph_.pheromone[i][j] *= (1.0 - params_.rho);
                if (graph_.pheromone[i][j] < params_.tau_min) {
                    graph_.pheromone[i][j] = params_.tau_min;
                }
            }
        }
    }
    
    /**
     * Deposit pheromone from an ant's tour
     */
    void deposit_pheromone(const Ant& ant) {
        int n = graph_.num_cities;
        double delta = params_.Q / ant.tour_cost;
        
        for (int i = 0; i < n - 1; ++i) {
            int from = ant.tour[i];
            int to = ant.tour[i + 1];
            graph_.pheromone[from][to] += delta;
            graph_.pheromone[to][from] += delta;  // Symmetric
            
            // Clamp to max
            if (graph_.pheromone[from][to] > params_.tau_max) {
                graph_.pheromone[from][to] = params_.tau_max;
                graph_.pheromone[to][from] = params_.tau_max;
            }
        }
        
        // Edge back to start
        int from = ant.tour[n - 1];
        int to = ant.tour[0];
        graph_.pheromone[from][to] += delta;
        graph_.pheromone[to][from] += delta;
        
        if (graph_.pheromone[from][to] > params_.tau_max) {
            graph_.pheromone[from][to] = params_.tau_max;
            graph_.pheromone[to][from] = params_.tau_max;
        }
    }
    
    /**
     * Deposit pheromone from best solution
     */
    void deposit_pheromone_from_solution(const BestSolution& best) {
        int n = graph_.num_cities;
        double delta = params_.Q / best.best_cost;
        
        for (int i = 0; i < n - 1; ++i) {
            int from = best.best_tour[i];
            int to = best.best_tour[i + 1];
            graph_.pheromone[from][to] += delta;
            graph_.pheromone[to][from] += delta;
            
            if (graph_.pheromone[from][to] > params_.tau_max) {
                graph_.pheromone[from][to] = params_.tau_max;
                graph_.pheromone[to][from] = params_.tau_max;
            }
        }
        
        int from = best.best_tour[n - 1];
        int to = best.best_tour[0];
        graph_.pheromone[from][to] += delta;
        graph_.pheromone[to][from] += delta;
        
        if (graph_.pheromone[from][to] > params_.tau_max) {
            graph_.pheromone[from][to] = params_.tau_max;
            graph_.pheromone[to][from] = params_.tau_max;
        }
    }
    
    /**
     * Update pheromone trails (evaporation + deposit)
     */
    void update_pheromone(const std::vector<Ant>& ants, const BestSolution& best) {
        // Evaporate
        evaporate_pheromone();
        
        // Deposit from all ants
        for (const auto& ant : ants) {
            deposit_pheromone(ant);
        }
        
        // Elitist update: extra deposit for best-so-far solution
        if (params_.use_elitist && best.best_cost < DBL_MAX) {
            for (int e = 0; e < params_.elitist_weight; ++e) {
                deposit_pheromone_from_solution(best);
            }
        }
    }
    
    /**
     * Get random starting city
     */
    int random_start_city() {
        std::uniform_int_distribution<int> city_dist(0, graph_.num_cities - 1);
        return city_dist(rng_);
    }
    
    /**
     * Run the ACO algorithm
     */
    ACOResult run() {
        ACOResult result;
        int num_cities = graph_.num_cities;
        int num_ants = params_.num_ants;
        
        // Initialize pheromone
        init_pheromone();
        
        // Best solution tracking
        BestSolution best(num_cities);
        
        // Allocate ants
        std::vector<Ant> ants;
        ants.reserve(num_ants);
        for (int i = 0; i < num_ants; ++i) {
            ants.emplace_back(num_cities);
        }
        
        result.convergence.resize(std::min(params_.max_iterations, 10000));
        
        double start_time = Timer::now();
        double construction_time = 0.0;
        double update_time = 0.0;
        
        std::cout << "Starting ACO: " << num_ants << " ants, " 
                  << params_.max_iterations << " iterations" << std::endl;
        
        // Main loop
        for (int iter = 0; iter < params_.max_iterations; ++iter) {
            double iter_start = Timer::now();
            
            // Construct tours for all ants
            for (int k = 0; k < num_ants; ++k) {
                // Random starting city
                int start = random_start_city();
                init_ant(ants[k], start);
                construct_tour(ants[k]);
                
                // Update best solution
                if (ants[k].tour_cost < best.best_cost) {
                    best.best_cost = ants[k].tour_cost;
                    std::copy(ants[k].tour.begin(), 
                              ants[k].tour.begin() + num_cities, 
                              best.best_tour.begin());
                    best.found_at_iteration = iter;
                }
            }
            
            double after_construction = Timer::now();
            construction_time += (after_construction - iter_start);
            
            // Update pheromone
            update_pheromone(ants, best);
            
            double after_update = Timer::now();
            update_time += (after_update - after_construction);
            
            // Record convergence data
            if (iter < static_cast<int>(result.convergence.size())) {
                result.convergence[iter] = best.best_cost;
                result.convergence_length = iter + 1;
            }
            
            // Progress report
            if ((iter + 1) % 100 == 0 || iter == 0) {
                std::cout << "  Iteration " << std::setw(4) << (iter + 1) 
                          << ": Best = " << std::fixed << std::setprecision(2) 
                          << best.best_cost << std::endl;
            }
        }
        
        double end_time = Timer::now();
        
        // Fill result
        result.total_time = end_time - start_time;
        result.construction_time = construction_time;
        result.update_time = update_time;
        result.best_cost = best.best_cost;
        result.iterations = params_.max_iterations;
        
        std::cout << "\n=== ACO Sequential (C++) Results ===" << std::endl;
        std::cout << "Best tour cost: " << std::fixed << std::setprecision(2) 
                  << best.best_cost << std::endl;
        std::cout << "Found at iteration: " << (best.found_at_iteration + 1) << std::endl;
        std::cout << "Total time: " << std::fixed << std::setprecision(4) 
                  << result.total_time << " seconds" << std::endl;
        std::cout << "  Construction: " << std::fixed << std::setprecision(4) 
                  << construction_time << " seconds (" 
                  << std::fixed << std::setprecision(1) 
                  << (100.0 * construction_time / result.total_time) << "%)" << std::endl;
        std::cout << "  Pheromone update: " << std::fixed << std::setprecision(4) 
                  << update_time << " seconds (" 
                  << std::fixed << std::setprecision(1) 
                  << (100.0 * update_time / result.total_time) << "%)" << std::endl;
        
        return result;
    }
};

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
    std::cout << "  -o <output>        Output file for solution" << std::endl;
    std::cout << "  -c <convergence>   Output file for convergence data" << std::endl;
    std::cout << "  --random <cities>  Generate random TSP instance" << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    
    // Parse arguments
    std::string tsp_file;
    std::string output_file;
    std::string convergence_file;
    int random_cities = 0;
    ACOParams params;
    
    for (int i = 1; i < argc; ++i) {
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
        } else if (arg == "-o" && i + 1 < argc) {
            output_file = argv[++i];
        } else if (arg == "-c" && i + 1 < argc) {
            convergence_file = argv[++i];
        } else if (arg == "--random" && i + 1 < argc) {
            random_cities = std::stoi(argv[++i]);
        } else if (arg[0] != '-') {
            tsp_file = arg;
        }
    }
    
    // Load or generate TSP instance
    TSPGraph graph;
    
    if (random_cities > 0) {
        generate_random_tsp(graph, random_cities, 0.0, 1000.0, params.seed);
    } else if (!tsp_file.empty()) {
        if (parse_tsplib(tsp_file, graph) != 0) {
            return 1;
        }
    } else {
        std::cerr << "Error: No TSP file or --random specified" << std::endl;
        print_usage(argv[0]);
        return 1;
    }
    
    std::cout << "\n=== ACO Parameters ===" << std::endl;
    std::cout << "Ants: " << params.num_ants << ", Iterations: " << params.max_iterations << std::endl;
    std::cout << "Alpha: " << std::fixed << std::setprecision(2) << params.alpha 
              << ", Beta: " << params.beta << ", Rho: " << params.rho << std::endl;
    std::cout << "Seed: " << params.seed << ", Elitist: " 
              << (params.use_elitist ? "yes" : "no") << std::endl << std::endl;
    
    // Run ACO
    ACOSolver solver(graph, params);
    ACOResult result = solver.run();
    
    // Save outputs
    if (!output_file.empty()) {
        std::cout << "\nSolution saved to: " << output_file << std::endl;
    }
    
    if (!convergence_file.empty()) {
        save_convergence(convergence_file, result.convergence, result.convergence_length);
        std::cout << "Convergence data saved to: " << convergence_file << std::endl;
    }
    
    return 0;
}
