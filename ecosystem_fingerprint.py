#!/usr/bin/env python3
"""
ecosystem_fingerprint.py - Lesion Ecosystem Fingerprint (Stage 5)
LEF = [D, H, F, A, I, T]
"""

import numpy as np
from pathlib import Path
import json
import pickle
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
STATE_DIR = DATASET_PATH / "123" / "results" / "states"
NETWORK_DIR = DATASET_PATH / "123" / "results" / "networks"
ENERGY_DIR = DATASET_PATH / "123" / "results" / "energy"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "fingerprints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_states():
    with open(STATE_DIR / "emergent_states.pkl", "rb") as f:
        return pickle.load(f)

def load_networks():
    with open(NETWORK_DIR / "interaction_networks.pkl", "rb") as f:
        return pickle.load(f)

def load_energy():
    with open(ENERGY_DIR / "ecosystem_energy.pkl", "rb") as f:
        return pickle.load(f)

def compute_ecosystem_fingerprint(patient_states, patient_network, patient_energy):
    """
    LEF = [D, H, F, A, I, T]
    D: state diversity
    H: ecological entropy
    F: fragmentation pressure
    A: dominance asymmetry
    I: interaction density
    T: transition complexity
    """
    
    n_states = patient_states["n_states"]
    n_voxels = patient_states["n_voxels"]
    
    # D: State diversity (number of states normalized)
    D = n_states / (n_voxels ** 0.5 + 1e-8)
    
    # H: Ecological entropy (distribution of state sizes)
    state_sizes = [s["size"] for s in patient_states["states"]]
    probs = np.array(state_sizes) / n_voxels
    H = -np.sum(probs * np.log(probs + 1e-8))
    
    # F: Fragmentation pressure (inverse of largest state proportion)
    largest_size = max(state_sizes) if state_sizes else 0
    F = 1.0 / (largest_size / n_voxels + 1e-8)
    
    # A: Dominance asymmetry (Gini coefficient of state sizes)
    sorted_sizes = np.sort(state_sizes)
    n = len(sorted_sizes)
    if n > 0:
        cumulative = np.cumsum(sorted_sizes)
        A = 1 - (2 * np.sum(cumulative) / (n * np.sum(sorted_sizes) + 1e-8))
    else:
        A = 0
    
    # I: Interaction density (from network)
    if patient_network:
        I = patient_network["edge_density"]
    else:
        I = 0
    
    # T: Transition complexity (mean degree from network)
    if patient_network:
        T = patient_network["mean_degree"]
    else:
        T = 0
    
    return {
        "D": float(D),
        "H": float(H),
        "F": float(F),
        "A": float(A),
        "I": float(I),
        "T": float(T),
        "fingerprint": [float(D), float(H), float(F), float(A), float(I), float(T)]
    }

if __name__ == "__main__":
    print("=" * 60)
    print("LESION ECOSYSTEM FINGERPRINT (LEF)")
    print("=" * 60)
    
    print("\n[1] Loading data...")
    state_data = load_states()
    network_data = load_networks()
    energy_data = load_energy()
    print(f"Loaded {len(state_data)} patients")
    
    print("\n[2] Computing ecosystem fingerprints...")
    
    all_fingerprints = []
    
    for i in range(len(state_data)):
        patient_states = state_data[i]
        patient_network = network_data[i] if i < len(network_data) else None
        patient_energy = energy_data[i] if i < len(energy_data) else None
        
        patient_id = patient_states["patient_id"]
        
        fingerprint = compute_ecosystem_fingerprint(
            patient_states, patient_network, patient_energy
        )
        
        result = {
            "patient_id": patient_id,
            "n_states": patient_states["n_states"],
            "n_voxels": patient_states["n_voxels"],
            "fingerprint": fingerprint["fingerprint"],
            "D": fingerprint["D"],
            "H": fingerprint["H"],
            "F": fingerprint["F"],
            "A": fingerprint["A"],
            "I": fingerprint["I"],
            "T": fingerprint["T"]
        }
        
        all_fingerprints.append(result)
        
        print(f"  {i+1}/{len(state_data)}: {patient_id} - LEF: [{fingerprint['D']:.3f}, {fingerprint['H']:.3f}, {fingerprint['F']:.3f}, {fingerprint['A']:.3f}, {fingerprint['I']:.3f}, {fingerprint['T']:.3f}]")
    
    print(f"\nProcessed {len(all_fingerprints)} patients")
    
    print("\n[3] Saving fingerprints...")
    
    with open(OUTPUT_DIR / "ecosystem_fingerprints.pkl", "wb") as f:
        pickle.dump(all_fingerprints, f)
    
    with open(OUTPUT_DIR / "ecosystem_fingerprints.json", "w") as f:
        json.dump(all_fingerprints, f, indent=2)
    
    # Summary statistics
    D_vals = [f["D"] for f in all_fingerprints]
    H_vals = [f["H"] for f in all_fingerprints]
    F_vals = [f["F"] for f in all_fingerprints]
    A_vals = [f["A"] for f in all_fingerprints]
    I_vals = [f["I"] for f in all_fingerprints]
    T_vals = [f["T"] for f in all_fingerprints]
    
    summary = {
        "n_patients": len(all_fingerprints),
        "D_mean": float(np.mean(D_vals)),
        "D_std": float(np.std(D_vals)),
        "H_mean": float(np.mean(H_vals)),
        "H_std": float(np.std(H_vals)),
        "F_mean": float(np.mean(F_vals)),
        "F_std": float(np.std(F_vals)),
        "A_mean": float(np.mean(A_vals)),
        "A_std": float(np.std(A_vals)),
        "I_mean": float(np.mean(I_vals)),
        "I_std": float(np.std(I_vals)),
        "T_mean": float(np.mean(T_vals)),
        "T_std": float(np.std(T_vals)),
        "output_dir": str(OUTPUT_DIR)
    }
    
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary:")
    print(f"  Patients: {len(all_fingerprints)}")
    print(f"  D (diversity): {summary['D_mean']:.3f} ± {summary['D_std']:.3f}")
    print(f"  H (entropy): {summary['H_mean']:.3f} ± {summary['H_std']:.3f}")
    print(f"  F (fragmentation): {summary['F_mean']:.3f} ± {summary['F_std']:.3f}")
    print(f"  A (asymmetry): {summary['A_mean']:.3f} ± {summary['A_std']:.3f}")
    print(f"  I (interaction): {summary['I_mean']:.3f} ± {summary['I_std']:.3f}")
    print(f"  T (transition): {summary['T_mean']:.3f} ± {summary['T_std']:.3f}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 60)