#!/bin/bash
# Benchmark script for ACO-TSP Parallel project
# Runs performance comparisons between different implementations

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="$PROJECT_ROOT/bin"
DATA_DIR="$PROJECT_ROOT/data/static"
RESULTS_DIR="$PROJECT_ROOT/results"

mkdir -p "$RESULTS_DIR"

# Benchmark parameters
ITERATIONS=500
NUM_ANTS=50
SEED=42

# Test instances
INSTANCES=("berlin52" "kroA100")

# Thread counts for scalability test
THREAD_COUNTS=(1 2 4 8 16)

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

timestamp() {
    date +"%Y%m%d_%H%M%S"
}

log() {
    echo -e "${GREEN}[BENCH]${NC} $1"
}

separator() {
    echo "=================================================================="
}

# ============================================================================
# Benchmark Functions
# ============================================================================

run_comparison() {
    log "Running comparison benchmark..."
    separator
    
    RESULT_FILE="$RESULTS_DIR/comparison_$(timestamp).csv"
    echo "instance,version,ants,iterations,best_cost,time_seconds" > "$RESULT_FILE"
    
    for instance in "${INSTANCES[@]}"; do
        TSP_FILE="$DATA_DIR/${instance}.tsp"
        
        if [ ! -f "$TSP_FILE" ]; then
            echo "Warning: $TSP_FILE not found, skipping..."
            continue
        fi
        
        log "Testing on $instance..."
        
        # Sequential
        if [ -f "$BIN_DIR/aco_sequential" ]; then
            log "  Running sequential..."
            OUTPUT=$("$BIN_DIR/aco_sequential" "$TSP_FILE" -n $NUM_ANTS -i $ITERATIONS -s $SEED 2>&1)
            BEST=$(echo "$OUTPUT" | grep "Best tour cost:" | awk '{print $4}')
            TIME=$(echo "$OUTPUT" | grep "Total time:" | awk '{print $3}')
            echo "${instance},sequential,${NUM_ANTS},${ITERATIONS},${BEST},${TIME}" >> "$RESULT_FILE"
        fi
        
        # OpenMP (max threads)
        if [ -f "$BIN_DIR/aco_openmp" ]; then
            log "  Running OpenMP..."
            OUTPUT=$("$BIN_DIR/aco_openmp" "$TSP_FILE" -n $NUM_ANTS -i $ITERATIONS -s $SEED 2>&1)
            BEST=$(echo "$OUTPUT" | grep "Best tour cost:" | awk '{print $4}')
            TIME=$(echo "$OUTPUT" | grep "Total time:" | awk '{print $3}')
            echo "${instance},openmp,${NUM_ANTS},${ITERATIONS},${BEST},${TIME}" >> "$RESULT_FILE"
        fi
        
        # CUDA
        if [ -f "$BIN_DIR/aco_cuda" ]; then
            log "  Running CUDA..."
            OUTPUT=$("$BIN_DIR/aco_cuda" "$TSP_FILE" -n $NUM_ANTS -i $ITERATIONS -s $SEED 2>&1)
            BEST=$(echo "$OUTPUT" | grep "Best tour cost:" | awk '{print $4}')
            TIME=$(echo "$OUTPUT" | grep "Total time:" | awk '{print $3}')
            echo "${instance},cuda,${NUM_ANTS},${ITERATIONS},${BEST},${TIME}" >> "$RESULT_FILE"
        fi
    done
    
    separator
    log "Comparison results saved to: $RESULT_FILE"
    cat "$RESULT_FILE"
}

run_scalability() {
    log "Running scalability benchmark..."
    separator
    
    RESULT_FILE="$RESULTS_DIR/scalability_$(timestamp).csv"
    echo "instance,threads,ants,iterations,best_cost,time_seconds,speedup" > "$RESULT_FILE"
    
    if [ ! -f "$BIN_DIR/aco_openmp" ]; then
        echo "Error: OpenMP binary not found. Build it first."
        return 1
    fi
    
    for instance in "${INSTANCES[@]}"; do
        TSP_FILE="$DATA_DIR/${instance}.tsp"
        
        if [ ! -f "$TSP_FILE" ]; then
            continue
        fi
        
        log "Scalability test on $instance..."
        
        # Get baseline (1 thread)
        OUTPUT=$("$BIN_DIR/aco_openmp" "$TSP_FILE" -t 1 -n $NUM_ANTS -i $ITERATIONS -s $SEED 2>&1)
        BASELINE_TIME=$(echo "$OUTPUT" | grep "Total time:" | awk '{print $3}')
        
        for threads in "${THREAD_COUNTS[@]}"; do
            log "  Running with $threads threads..."
            OUTPUT=$("$BIN_DIR/aco_openmp" "$TSP_FILE" -t $threads -n $NUM_ANTS -i $ITERATIONS -s $SEED 2>&1)
            BEST=$(echo "$OUTPUT" | grep "Best tour cost:" | awk '{print $4}')
            TIME=$(echo "$OUTPUT" | grep "Total time:" | awk '{print $3}')
            SPEEDUP=$(echo "scale=4; $BASELINE_TIME / $TIME" | bc 2>/dev/null || echo "N/A")
            echo "${instance},${threads},${NUM_ANTS},${ITERATIONS},${BEST},${TIME},${SPEEDUP}" >> "$RESULT_FILE"
        done
    done
    
    separator
    log "Scalability results saved to: $RESULT_FILE"
    cat "$RESULT_FILE"
}

run_ant_scaling() {
    log "Running ant count scaling benchmark..."
    separator
    
    RESULT_FILE="$RESULTS_DIR/ant_scaling_$(timestamp).csv"
    echo "instance,version,ants,iterations,best_cost,time_seconds" > "$RESULT_FILE"
    
    ANT_COUNTS=(10 25 50 100 200 500)
    
    for instance in "${INSTANCES[@]}"; do
        TSP_FILE="$DATA_DIR/${instance}.tsp"
        
        if [ ! -f "$TSP_FILE" ]; then
            continue
        fi
        
        log "Ant scaling test on $instance..."
        
        for ants in "${ANT_COUNTS[@]}"; do
            log "  Testing with $ants ants..."
            
            # Sequential
            if [ -f "$BIN_DIR/aco_sequential" ]; then
                OUTPUT=$("$BIN_DIR/aco_sequential" "$TSP_FILE" -n $ants -i $ITERATIONS -s $SEED 2>&1)
                BEST=$(echo "$OUTPUT" | grep "Best tour cost:" | awk '{print $4}')
                TIME=$(echo "$OUTPUT" | grep "Total time:" | awk '{print $3}')
                echo "${instance},sequential,${ants},${ITERATIONS},${BEST},${TIME}" >> "$RESULT_FILE"
            fi
            
            # OpenMP
            if [ -f "$BIN_DIR/aco_openmp" ]; then
                OUTPUT=$("$BIN_DIR/aco_openmp" "$TSP_FILE" -n $ants -i $ITERATIONS -s $SEED 2>&1)
                BEST=$(echo "$OUTPUT" | grep "Best tour cost:" | awk '{print $4}')
                TIME=$(echo "$OUTPUT" | grep "Total time:" | awk '{print $3}')
                echo "${instance},openmp,${ants},${ITERATIONS},${BEST},${TIME}" >> "$RESULT_FILE"
            fi
            
            # CUDA
            if [ -f "$BIN_DIR/aco_cuda" ]; then
                OUTPUT=$("$BIN_DIR/aco_cuda" "$TSP_FILE" -n $ants -i $ITERATIONS -s $SEED 2>&1)
                BEST=$(echo "$OUTPUT" | grep "Best tour cost:" | awk '{print $4}')
                TIME=$(echo "$OUTPUT" | grep "Total time:" | awk '{print $3}')
                echo "${instance},cuda,${ants},${ITERATIONS},${BEST},${TIME}" >> "$RESULT_FILE"
            fi
        done
    done
    
    separator
    log "Ant scaling results saved to: $RESULT_FILE"
}

run_convergence() {
    log "Running convergence benchmark..."
    separator
    
    CONV_DIR="$RESULTS_DIR/convergence_$(timestamp)"
    mkdir -p "$CONV_DIR"
    
    for instance in "${INSTANCES[@]}"; do
        TSP_FILE="$DATA_DIR/${instance}.tsp"
        
        if [ ! -f "$TSP_FILE" ]; then
            continue
        fi
        
        log "Convergence test on $instance..."
        
        # Sequential
        if [ -f "$BIN_DIR/aco_sequential" ]; then
            "$BIN_DIR/aco_sequential" "$TSP_FILE" -n $NUM_ANTS -i $ITERATIONS -s $SEED \
                -c "$CONV_DIR/${instance}_sequential.csv" > /dev/null 2>&1
        fi
        
        # OpenMP
        if [ -f "$BIN_DIR/aco_openmp" ]; then
            "$BIN_DIR/aco_openmp" "$TSP_FILE" -n $NUM_ANTS -i $ITERATIONS -s $SEED \
                -c "$CONV_DIR/${instance}_openmp.csv" > /dev/null 2>&1
        fi
        
        # CUDA
        if [ -f "$BIN_DIR/aco_cuda" ]; then
            "$BIN_DIR/aco_cuda" "$TSP_FILE" -n $NUM_ANTS -i $ITERATIONS -s $SEED \
                -c "$CONV_DIR/${instance}_cuda.csv" > /dev/null 2>&1
        fi
    done
    
    separator
    log "Convergence data saved to: $CONV_DIR"
}

run_all() {
    log "Running all benchmarks..."
    separator
    
    run_comparison
    echo ""
    run_scalability
    echo ""
    run_ant_scaling
    echo ""
    run_convergence
    
    separator
    log "All benchmarks complete!"
    log "Results saved to: $RESULTS_DIR"
}

# ============================================================================
# Main
# ============================================================================

case "${1:-all}" in
    comparison)
        run_comparison
        ;;
    scalability)
        run_scalability
        ;;
    ant-scaling)
        run_ant_scaling
        ;;
    convergence)
        run_convergence
        ;;
    all)
        run_all
        ;;
    *)
        echo "Usage: $0 {comparison|scalability|ant-scaling|convergence|all}"
        echo ""
        echo "Benchmarks:"
        echo "  comparison   - Compare sequential, OpenMP, and CUDA performance"
        echo "  scalability  - Test OpenMP scaling with different thread counts"
        echo "  ant-scaling  - Test performance with different ant counts"
        echo "  convergence  - Record convergence data for plotting"
        echo "  all          - Run all benchmarks"
        exit 1
        ;;
esac
