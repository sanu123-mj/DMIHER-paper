#!/usr/bin/env python3
"""
energy_optimization.py - Ecosystem Stability Optimization (Stage 3b)
FAST VERSION: Uses sampled ecosystem space, not full pairwise distances
"""

import numpy as np
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
STATE_DIR = DATASET_PATH / "123" / "results" / "states"
LOCAL_IDENTITY_DIR = DATASET_PATH / "123" / "results" / "local_identity"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "energy"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA = 0.5
GAMMA = 1.0
SAMPLE_SIZE = 500

def load_states():
    with open(STATE_DIR / "emergent_states.pkl", "rb") as f:
        return pickle.load(f)

def load_identities():
    with open(LOCAL_IDENTITY_DIR / "local_identities.pkl", "rb") as f:
        return pickle.load(f)

def compute_energy_fast(identities, states, lambda_val=LAMBDA, gamma_val=GAMMA):
    """E = sum(phi_i) + lambda * sum(psi_ij) + gamma * sum(Gamma(S_k))"""
    n = len(identities)
    if n == 0:
        return 0, {}, {}
    
    # If large, sample for psi computation
    if n > SAMPLE_SIZE:
        # Sample voxels for pairwise computation
        np.random.seed(42)
        sample_idx = np.random.choice(n, SAMPLE_SIZE, replace=False)
        sample_identities = identities[sample_idx]
        
        # Compute distances on sample
        from scipy.spatial.distance import cdist
        dist = cdist(sample_identities, sample_identities, metric='euclidean')
        np.fill_diagonal(dist, np.inf)
        
        # phi_i: local ecological potential (on sample)
        phi_sample = 1.0 / (np.mean(dist, axis=1) + 1e-8)
        energy_phi = np.mean(phi_sample) * n / SAMPLE_SIZE
        
        # psi_ij: compatibility tension (on sample)
        C = np.exp(-(dist ** 2) / 1.0)
        np.fill_diagonal(C, 0)
        psi_sample = 1.0 - C
        energy_psi = np.mean(psi_sample) * (n * n) / (SAMPLE_SIZE * SAMPLE_SIZE)
        
    else:
        # Full computation for small lesions
        from scipy.spatial.distance import cdist
        dist = cdist(identities, identities, metric='euclidean')
        np.fill_diagonal(dist, np.inf)
        
        phi = 1.0 / (np.mean(dist, axis=1) + 1e-8)
        energy_phi = np.sum(phi)
        
        C = np.exp(-(dist ** 2) / 1.0)
        np.fill_diagonal(C, 0)
        psi = 1.0 - C
        energy_psi = np.sum(psi) / (n * n + 1e-8)
    
    # Gamma(S_k): state coherence
    gamma_terms = {}
    total_gamma = 0
    
    for state_id, voxels in states.items():
        if len(voxels) > 0:
            state_identities = identities[voxels]
            coherence = 1.0 / (np.std(state_identities) + 1e-8)
            gamma_terms[state_id] = float(coherence)
            total_gamma += coherence
    
    energy_gamma = total_gamma / len(states) if len(states) > 0 else 0
    
    total_energy = energy_phi + lambda_val * energy_psi + gamma_val * energy_gamma
    
    return float(total_energy), {
        "phi": float(energy_phi),
        "psi": float(energy_psi),
        "gamma": float(energy_gamma)
    }, gamma_terms

def compute_stability_fast(identities):
    """Compute stability using sampled distances."""
    n = len(identities)
    if n < 2:
        return 0
    
    if n > SAMPLE_SIZE:
        np.random.seed(42)
        sample_idx = np.random.choice(n, min(SAMPLE_SIZE, n), replace=False)
        sample_identities = identities[sample_idx]
        from scipy.spatial.distance import cdist
        dist = cdist(sample_identities, sample_identities, metric='euclidean')
        mean_dist = np.mean(dist)
    else:
        from scipy.spatial.distance import cdist
        dist = cdist(identities, identities, metric='euclidean')
        mean_dist = np.mean(dist)
    
    stability = 1.0 / (mean_dist + 1e-8)
    return float(stability)

if __name__ == "__main__":
    print("=" * 60)
    print("ECOSYSTEM ENERGY OPTIMIZATION (FAST)")
    print("=" * 60)
    
    print("\n[1] Loading data...")
    state_data = load_states()
    identity_data = load_identities()
    print(f"Loaded {len(state_data)} patients")
    
    print("\n[2] Computing ecosystem energy (FAST)...")
    
    all_energies = []
    
    for i, patient in enumerate(state_data):
        patient_id = patient["patient_id"]
        
        identities = None
        for p in identity_data:
            if p["patient_id"] == patient_id:
                identities = np.array(p["identities"])
                break
        
        if identities is None or len(identities) < 3:
            continue
        
        states = {}
        for state in patient["states"]:
            states[state["state_id"]] = state["voxel_indices"]
        
        total_energy, components, gamma_terms = compute_energy_fast(identities, states)
        stability = compute_stability_fast(identities)
        
        patient_energy = {
            "patient_id": patient_id,
            "total_energy": total_energy,
            "components": components,
            "stability": stability,
            "n_states": patient["n_states"],
            "n_voxels": patient["n_voxels"]
        }
        
        all_energies.append(patient_energy)
        
        # Show progress with numbers
        print(f"  {i+1}/{len(state_data)}: {patient_id} - Energy: {total_energy:.4f}, States: {patient['n_states']}")
    
    print(f"\nProcessed {len(all_energies)} patients")
    
    print("\n[3] Saving energy results...")
    
    with open(OUTPUT_DIR / "ecosystem_energy.pkl", "wb") as f:
        pickle.dump(all_energies, f)
    
    with open(OUTPUT_DIR / "ecosystem_energy.json", "w") as f:
        json.dump(all_energies, f, indent=2)
    
    summary = {
        "n_patients": len(all_energies),
        "mean_total_energy": float(np.mean([e["total_energy"] for e in all_energies])),
        "std_total_energy": float(np.std([e["total_energy"] for e in all_energies])),
        "mean_stability": float(np.mean([e["stability"] for e in all_energies])),
        "lambda": LAMBDA,
        "gamma": GAMMA,
        "sample_size": SAMPLE_SIZE,
        "output_dir": str(OUTPUT_DIR)
    }
    
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary:")
    print(f"  Patients: {len(all_energies)}")
    print(f"  Mean total energy: {summary['mean_total_energy']:.4f}")
    print(f"  Mean stability: {summary['mean_stability']:.4f}")
    print(f"  Sample size used: {SAMPLE_SIZE}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 60)