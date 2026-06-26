#!/usr/bin/env python3
"""
generate_figure2.py - Lesion Ecosystem Fingerprint and Organizational Spectrum
MICCAI-compliant figure (single output, high resolution, no text inside)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 8
matplotlib.rcParams['axes.linewidth'] = 0.8

from pathlib import Path
import json
import pickle

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
FINGERPRINT_DIR = DATASET_PATH / "123" / "results" / "fingerprints"
COLLAPSE_DIR = DATASET_PATH / "123" / "results" / "collapse_index_v3"
OUTPUT_DIR = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset/123/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_fingerprints():
    with open(FINGERPRINT_DIR / "ecosystem_fingerprints.pkl", "rb") as f:
        return pickle.load(f)

def load_collapse():
    with open(COLLAPSE_DIR / "ecosystem_collapse_v3.pkl", "rb") as f:
        return pickle.load(f)

def generate_figure2():
    fingerprint_data = load_fingerprints()
    collapse_data = load_collapse()
    
    # Select representative patients
    rep_patients = {
        'Very Low': {'idx': None, 'states': 5},
        'Low': {'idx': None, 'states': 12},
        'Medium': {'idx': None, 'states': 75},
        'High': {'idx': None, 'states': 317},
        'Very High': {'idx': None, 'states': 922}
    }
    
    for i, fp in enumerate(fingerprint_data):
        n = fp['n_states']
        if n <= 5 and rep_patients['Very Low']['idx'] is None:
            rep_patients['Very Low']['idx'] = i
        elif 10 <= n <= 15 and rep_patients['Low']['idx'] is None:
            rep_patients['Low']['idx'] = i
        elif 70 <= n <= 80 and rep_patients['Medium']['idx'] is None:
            rep_patients['Medium']['idx'] = i
        elif 300 <= n <= 320 and rep_patients['High']['idx'] is None:
            rep_patients['High']['idx'] = i
        elif n >= 900 and rep_patients['Very High']['idx'] is None:
            rep_patients['Very High']['idx'] = i
    
    # Build figure
    fig = plt.figure(figsize=(8.5, 4.2))
    
    # Part (a): Radar plots - 2x3 layout
    ax_radar = plt.subplot(1, 3, 1)
    
    components = ['D', 'H', 'F', 'A', 'I', 'T']
    angles = np.linspace(0, 2 * np.pi, len(components), endpoint=False).tolist()
    angles += angles[:1]
    
    colors = ['#1a237e', '#2e7d32', '#f9a825', '#e65100', '#c62828']
    
    for idx, (label, info) in enumerate(rep_patients.items()):
        if info['idx'] is not None:
            fp = fingerprint_data[info['idx']]
            values = [fp[c] for c in components]
            # Normalize each component to 0-1 for radar
            max_vals = {'D': 35, 'H': 7, 'F': 1000, 'A': 1, 'I': 1, 'T': 20}
            values_norm = [min(v / max_vals[c], 1.0) for v, c in zip(values, components)]
            values_norm += values_norm[:1]
            
            ax_radar.plot(angles, values_norm, linewidth=1.5, color=colors[idx], alpha=0.7)
            ax_radar.fill(angles, values_norm, alpha=0.15, color=colors[idx])
    
    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(components, fontsize=7)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_yticks([0.25, 0.5, 0.75])
    ax_radar.set_yticklabels(['0.25', '0.50', '0.75'], fontsize=6)
    ax_radar.grid(True, alpha=0.3)
    ax_radar.set_title('(a)', fontsize=9, fontweight='bold', loc='left')
    
    # Part (b): LEF Heatmap
    ax_heatmap = plt.subplot(1, 3, 2)
    
    # Build matrix
    n_patients = len(fingerprint_data)
    lef_matrix = np.zeros((n_patients, 6))
    for i, fp in enumerate(fingerprint_data):
        lef_matrix[i, 0] = fp['D'] / 35.0
        lef_matrix[i, 1] = fp['H'] / 7.0
        lef_matrix[i, 2] = np.minimum(fp['F'] / 1000.0, 1.0)
        lef_matrix[i, 3] = (fp['A'] + 0.2) / 1.0
        lef_matrix[i, 4] = fp['I']
        lef_matrix[i, 5] = np.minimum(fp['T'] / 20.0, 1.0)
    
    im = ax_heatmap.imshow(lef_matrix, aspect='auto', cmap='viridis', interpolation='nearest')
    ax_heatmap.set_xticks(range(6))
    ax_heatmap.set_xticklabels(['D', 'H', 'F', 'A', 'I', 'T'], fontsize=7)
    ax_heatmap.set_yticks([0, n_patients-1])
    ax_heatmap.set_yticklabels(['1', str(n_patients)], fontsize=6)
    ax_heatmap.set_xlabel('LEF Components', fontsize=8)
    ax_heatmap.set_title('(b)', fontsize=9, fontweight='bold', loc='left')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax_heatmap, fraction=0.05, pad=0.01)
    cbar.set_ticks([0, 0.5, 1.0])
    cbar.set_ticklabels(['0', '0.5', '1.0'], fontsize=6)
    
    # Part (c): ECI vs State Count
    ax_scatter = plt.subplot(1, 3, 3)
    
    # Get ECI values
    eci_values = []
    state_counts = []
    for fp in fingerprint_data:
        patient_id = fp['patient_id']
        for c in collapse_data:
            if c['patient_id'] == patient_id:
                eci_values.append(c['ECI_v3'])
                state_counts.append(fp['n_states'])
                break
    
    eci_values = np.array(eci_values)
    state_counts = np.array(state_counts)
    
    # Scatter
    ax_scatter.scatter(state_counts, eci_values, s=8, c='#1a237e', alpha=0.6, edgecolors='none')
    
    # Add trend line
    z = np.polyfit(state_counts, eci_values, 1)
    p = np.poly1d(z)
    x_trend = np.linspace(0, max(state_counts), 100)
    ax_scatter.plot(x_trend, p(x_trend), 'r-', linewidth=1.5, alpha=0.7)
    
    # Add correlation annotation
    from scipy.stats import spearmanr
    rho, p_val = spearmanr(state_counts, eci_values)
    ax_scatter.text(0.05, 0.95, r'$\rho = %.3f$' % rho, transform=ax_scatter.transAxes, 
                    fontsize=7, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    ax_scatter.text(0.05, 0.88, r'$p = %.4f$' % p_val, transform=ax_scatter.transAxes,
                    fontsize=7, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    ax_scatter.set_xlabel('Number of States', fontsize=8)
    ax_scatter.set_ylabel('ECI', fontsize=8)
    ax_scatter.set_xlim(0, max(state_counts) * 1.05)
    ax_scatter.set_ylim(-0.05, max(eci_values) * 1.1)
    ax_scatter.grid(True, alpha=0.3)
    ax_scatter.set_title('(c)', fontsize=9, fontweight='bold', loc='left')
    
    # Adjust layout
    plt.tight_layout(pad=0.3, w_pad=0.5)
    
    # Save high resolution
    plt.savefig(OUTPUT_DIR / 'figure2_lef_spectrum.png', dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(OUTPUT_DIR / 'figure2_lef_spectrum.pdf', bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Figure 2 saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    generate_figure2()