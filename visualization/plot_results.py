#!/usr/bin/env python3
"""
Visualization tools for ACO-TSP Parallel project.

Usage:
    python plot_results.py convergence <file1.csv> [file2.csv ...]
    python plot_results.py comparison <results.csv>
    python plot_results.py scalability <results.csv>
    python plot_results.py tour <tsp_file> <tour_file>
"""

import sys
import os
import argparse
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError:
    print("Error: matplotlib not installed. Install with: pip install matplotlib")
    sys.exit(1)

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6', '#f39c12']


def load_convergence_data(filepath):
    """Load convergence CSV data."""
    data = {'iteration': [], 'best_cost': []}
    with open(filepath, 'r') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                data['iteration'].append(int(parts[0]))
                data['best_cost'].append(float(parts[1]))
    return data


def plot_convergence(files, output=None):
    """Plot convergence curves from multiple files."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, filepath in enumerate(files):
        data = load_convergence_data(filepath)
        label = os.path.splitext(os.path.basename(filepath))[0]
        ax.plot(data['iteration'], data['best_cost'], 
                label=label, color=COLORS[i % len(COLORS)], linewidth=2)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Best Tour Cost', fontsize=12)
    ax.set_title('ACO Convergence Comparison', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output:
        plt.savefig(output, dpi=150)
        print(f"Saved to {output}")
    else:
        plt.show()


def plot_comparison(filepath, output=None):
    """Plot comparison bar chart from benchmark results."""
    import csv
    
    data = {}
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            instance = row['instance']
            version = row['version']
            time = float(row['time_seconds'])
            
            if instance not in data:
                data[instance] = {}
            data[instance][version] = time
    
    instances = list(data.keys())
    versions = sorted(set(v for inst in data.values() for v in inst.keys()))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(instances))
    width = 0.25
    
    for i, version in enumerate(versions):
        times = [data[inst].get(version, 0) for inst in instances]
        ax.bar(x + i * width, times, width, label=version.capitalize(), 
               color=COLORS[i % len(COLORS)])
    
    ax.set_xlabel('TSP Instance', fontsize=12)
    ax.set_ylabel('Time (seconds)', fontsize=12)
    ax.set_title('Performance Comparison', fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels(instances)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if output:
        plt.savefig(output, dpi=150)
        print(f"Saved to {output}")
    else:
        plt.show()


def plot_scalability(filepath, output=None):
    """Plot scalability analysis from benchmark results."""
    import csv
    
    data = {}
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            instance = row['instance']
            threads = int(row['threads'])
            time = float(row['time_seconds'])
            speedup = row.get('speedup', 'N/A')
            
            if instance not in data:
                data[instance] = {'threads': [], 'time': [], 'speedup': []}
            data[instance]['threads'].append(threads)
            data[instance]['time'].append(time)
            try:
                data[instance]['speedup'].append(float(speedup))
            except:
                data[instance]['speedup'].append(threads)  # Ideal
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Time plot
    for i, (instance, values) in enumerate(data.items()):
        ax1.plot(values['threads'], values['time'], 'o-', 
                label=instance, color=COLORS[i % len(COLORS)], linewidth=2, markersize=8)
    
    ax1.set_xlabel('Number of Threads', fontsize=12)
    ax1.set_ylabel('Time (seconds)', fontsize=12)
    ax1.set_title('Execution Time vs Thread Count', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Speedup plot
    for i, (instance, values) in enumerate(data.items()):
        ax2.plot(values['threads'], values['speedup'], 'o-', 
                label=instance, color=COLORS[i % len(COLORS)], linewidth=2, markersize=8)
    
    # Ideal speedup line
    max_threads = max(max(v['threads']) for v in data.values())
    ax2.plot([1, max_threads], [1, max_threads], 'k--', alpha=0.5, label='Ideal')
    
    ax2.set_xlabel('Number of Threads', fontsize=12)
    ax2.set_ylabel('Speedup', fontsize=12)
    ax2.set_title('Speedup vs Thread Count', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output:
        plt.savefig(output, dpi=150)
        print(f"Saved to {output}")
    else:
        plt.show()


def load_tsp(filepath):
    """Load TSPLIB file."""
    cities = {}
    reading_coords = False
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if 'NODE_COORD_SECTION' in line:
                reading_coords = True
            elif 'EOF' in line or 'EDGE_WEIGHT_SECTION' in line:
                break
            elif reading_coords:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        idx = int(parts[0])
                        x = float(parts[1])
                        y = float(parts[2])
                        cities[idx] = (x, y)
                    except:
                        pass
    
    return cities


def load_tour(filepath):
    """Load tour file."""
    tour = []
    reading_tour = False
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if 'TOUR:' in line:
                reading_tour = True
            elif reading_tour:
                try:
                    city = int(line)
                    if city >= 0:
                        tour.append(city)
                except:
                    pass
    
    return tour


def plot_tour(tsp_file, tour_file, output=None):
    """Plot TSP tour."""
    cities = load_tsp(tsp_file)
    tour = load_tour(tour_file)
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot cities
    xs = [cities[i][0] for i in cities]
    ys = [cities[i][1] for i in cities]
    ax.scatter(xs, ys, c='#3498db', s=100, zorder=3)
    
    # Label cities
    for idx, (x, y) in cities.items():
        ax.annotate(str(idx), (x, y), textcoords="offset points", 
                   xytext=(5, 5), ha='left', fontsize=8)
    
    # Plot tour
    if tour:
        for i in range(len(tour)):
            from_city = tour[i]
            to_city = tour[(i + 1) % len(tour)]
            x1, y1 = cities[from_city]
            x2, y2 = cities[to_city]
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                       arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5))
    
    ax.set_xlabel('X Coordinate', fontsize=12)
    ax.set_ylabel('Y Coordinate', fontsize=12)
    ax.set_title('TSP Tour Visualization', fontsize=14)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output:
        plt.savefig(output, dpi=150)
        print(f"Saved to {output}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='ACO-TSP Visualization Tools')
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Convergence
    conv_parser = subparsers.add_parser('convergence', help='Plot convergence curves')
    conv_parser.add_argument('files', nargs='+', help='Convergence CSV files')
    conv_parser.add_argument('-o', '--output', help='Output file (PNG)')
    
    # Comparison
    comp_parser = subparsers.add_parser('comparison', help='Plot comparison bar chart')
    comp_parser.add_argument('file', help='Comparison CSV file')
    comp_parser.add_argument('-o', '--output', help='Output file (PNG)')
    
    # Scalability
    scale_parser = subparsers.add_parser('scalability', help='Plot scalability analysis')
    scale_parser.add_argument('file', help='Scalability CSV file')
    scale_parser.add_argument('-o', '--output', help='Output file (PNG)')
    
    # Tour
    tour_parser = subparsers.add_parser('tour', help='Visualize TSP tour')
    tour_parser.add_argument('tsp_file', help='TSPLIB file')
    tour_parser.add_argument('tour_file', help='Tour solution file')
    tour_parser.add_argument('-o', '--output', help='Output file (PNG)')
    
    args = parser.parse_args()
    
    if args.command == 'convergence':
        plot_convergence(args.files, args.output)
    elif args.command == 'comparison':
        plot_comparison(args.file, args.output)
    elif args.command == 'scalability':
        plot_scalability(args.file, args.output)
    elif args.command == 'tour':
        plot_tour(args.tsp_file, args.tour_file, args.output)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
