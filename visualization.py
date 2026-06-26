#!/usr/bin/env python3
"""
visualization.py - Generate MICCAI-ready visualizations
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
FINGERPRINT_DIR = DATASET_PATH / "123" / "results" / "fingerprints"
NETWORK_DIR = DATASET_PATH / "123" / "results" / "networks"
COLLAPSE_DIR = DATASET_PATH / "123" / "results" / "collapse_index"
PREPROCESSED_DIR = DATASET_PATH / "123" / "results" / "preprocessed"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_fingerprints():
    with open(FINGERPRINT_DIR / "ecosystem_fingerprints.pkl", "rb") as f:
        return pickle.load(f)

def load_networks():
    with open(NETWORK_DIR / "interaction_networks.pkl", "rb") as f:
        return pickle.load(f)

def load_collapse():
    with open(COLLAPSE_DIR / "collapse_index.pkl", "rb") as f:
        return pickle.load(f)

def load_preprocessed():
    with open(PREPROCESSED_DIR / "preprocessed_lesions.pkl", "rb") as f:
        return pickle.load(f)

def create_eci_vs_volume_plot(eci_data, preprocessed_data):
    """Figure 1: ECI vs Lesion Volume - MICCAI key figure"""
    volumes = []
    eci_values = []
    
    for eci in eci_data:
        for prep in preprocessed_data:
            if prep["patient_id"] == eci["patient_id"]:
                volumes.append(prep["original_volume"])
                eci_values.append(eci["ECI"])
                break
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(volumes, eci_values, alpha=0.6, s=50, c='blue')
    ax.set_xlabel('Lesion Volume (mm³)', fontsize=12)
    ax.set_ylabel('Ecosystem Collapse Index (ECI)', fontsize=12)
    ax.set_title('Figure 1: ECI vs Lesion Volume', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Add correlation
    corr = np.corrcoef(volumes, eci_values)[0,1]
    ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax.transAxes, 
            fontsize=12, verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure1_eci_vs_volume.png", dpi=300)
    plt.close()

def create_fingerprint_heatmap(fingerprint_data):
    """Figure 2: Fingerprint heatmap - shows patient diversity"""
    fp_matrix = np.array([f["fingerprint"] for f in fingerprint_data])
    
    fig, ax = plt.subplots(figsize=(14, 10))
    im = ax.imshow(fp_matrix, aspect='auto', cmap='viridis')
    ax.set_xlabel('Fingerprint Components [D, H, F, A, I, T]', fontsize=12)
    ax.set_ylabel('Patient ID', fontsize=12)
    ax.set_title('Figure 2: Lesion Ecosystem Fingerprint Matrix', fontsize=14)
    plt.colorbar(im, label='Value')
    
    # Add patient labels every 10
    ax.set_yticks(range(0, len(fingerprint_data), 10))
    ax.set_yticklabels([f"{f['patient_id']}" for f in fingerprint_data[::10]])
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure2_fingerprint_heatmap.png", dpi=300)
    plt.close()

def create_state_distribution_plot(eci_data):
    """Figure 3: State distribution vs ECI"""
    n_states = [e["n_states"] for e in eci_data]
    eci_values = [e["ECI"] for e in eci_data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(n_states, eci_values, alpha=0.6, s=50, c='green')
    ax.set_xlabel('Number of Emergent States', fontsize=12)
    ax.set_ylabel('Ecosystem Collapse Index (ECI)', fontsize=12)
    ax.set_title('Figure 3: Number of States vs ECI', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Add correlation
    corr = np.corrcoef(n_states, eci_values)[0,1]
    ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax.transAxes,
            fontsize=12, verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure3_states_vs_eci.png", dpi=300)
    plt.close()

def create_eci_distribution_plot(eci_data):
    """Figure 4: ECI distribution histogram"""
    eci_values = [e["ECI"] for e in eci_data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(eci_values, bins=20, color='purple', edgecolor='black', alpha=0.7)
    ax.axvline(np.mean(eci_values), color='red', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(eci_values):.3f}')
    ax.axvline(np.median(eci_values), color='blue', linestyle='--', linewidth=2,
               label=f'Median: {np.median(eci_values):.3f}')
    ax.set_xlabel('Ecosystem Collapse Index (ECI)', fontsize=12)
    ax.set_ylabel('Number of Patients', fontsize=12)
    ax.set_title('Figure 4: ECI Distribution Across Patients', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure4_eci_distribution.png", dpi=300)
    plt.close()

def create_network_metrics_plot(network_data):
    """Figure 5: Network metrics comparison"""
    n_nodes = [n["n_nodes"] for n in network_data]
    n_edges = [n["n_edges"] for n in network_data]
    edge_density = [n["edge_density"] for n in network_data]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Nodes
    axes[0].hist(n_nodes, bins=20, color='blue', alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Number of Nodes', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('Network Nodes Distribution', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Edges
    axes[1].hist(n_edges, bins=20, color='green', alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Number of Edges', fontsize=11)
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_title('Network Edges Distribution', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    # Edge density
    axes[2].hist(edge_density, bins=20, color='red', alpha=0.7, edgecolor='black')
    axes[2].set_xlabel('Edge Density', fontsize=11)
    axes[2].set_ylabel('Count', fontsize=11)
    axes[2].set_title('Edge Density Distribution', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Figure 5: Network Architecture Statistics', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure5_network_metrics.png", dpi=300)
    plt.close()

def create_component_contribution_plot(fingerprint_data):
    """Figure 6: Fingerprint component contributions"""
    components = ['D', 'H', 'F', 'A', 'I', 'T']
    values = np.array([[f[comp] for comp in components] for f in fingerprint_data])
    means = np.mean(values, axis=0)
    stds = np.std(values, axis=0)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(components, means, yerr=stds, capsize=5, color='steelblue', alpha=0.7)
    ax.set_xlabel('Fingerprint Components', fontsize=12)
    ax.set_ylabel('Mean Value', fontsize=12)
    ax.set_title('Figure 6: Average Fingerprint Component Contributions', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure6_component_contributions.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    print("=" * 60)
    print("MICCAI VISUALIZATION GENERATION")
    print("=" * 60)
    
    print("\n[1] Loading data...")
    fingerprint_data = load_fingerprints()
    network_data = load_networks()
    collapse_data = load_collapse()
    preprocessed_data = load_preprocessed()
    print(f"Loaded {len(fingerprint_data)} patients")
    
    print("\n[2] Generating figures...")
    
    create_eci_vs_volume_plot(collapse_data, preprocessed_data)
    print("  Created: figure1_eci_vs_volume.png")
    
    create_fingerprint_heatmap(fingerprint_data)
    print("  Created: figure2_fingerprint_heatmap.png")
    
    create_state_distribution_plot(collapse_data)
    print("  Created: figure3_states_vs_eci.png")
    
    create_eci_distribution_plot(collapse_data)
    print("  Created: figure4_eci_distribution.png")
    
    create_network_metrics_plot(network_data)
    print("  Created: figure5_network_metrics.png")
    
    create_component_contribution_plot(fingerprint_data)
    print("  Created: figure6_component_contributions.png")
    
    print("\n[3] Summary saved to:")
    print(f"  {OUTPUT_DIR}")
    print("=" * 60)