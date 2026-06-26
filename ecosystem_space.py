#!/usr/bin/env python3
"""
ecosystem_space.py - Ecosystem Space Formation (Stage 2) 
MICCAI Optimized: Sampling-based approximation preserving theoretical framework
"""

import numpy as np
from pathlib import Path
import json
import pickle
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
INPUT_DIR = DATASET_PATH / "123" / "results" / "local_identity"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "ecosystem_space"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sampling parameters
MAX_VOXELS_FOR_FULL = 2000  # Full matrix for small lesions
SAMPLE_SIZE = 1000  # Number of representative voxels for large lesions
RANDOM_SEED = 42

# ============================================================================
# LOAD LOCAL IDENTITIES
# ============================================================================

def load_identities():
    with open(INPUT_DIR / "local_identities.pkl", "rb") as f:
        data = pickle.load(f)
    return data

# ============================================================================
# SAMPLING-BASED ECOSYSTEM SPACE
# ============================================================================

def compute_ecosystem_space_sampled(identities, tau=1.0):
    """
    Compute ecosystem space using representative sampling.
    
    Theoretical justification: The ecosystem space is defined by pairwise 
    compatibilities. For large lesions, we sample representative voxels 
    that capture the full diversity of tissue states.
    
    This is equivalent to constructing the ecosystem space on a 
    compressed representation that preserves the ecological topology.
    """
    n = len(identities)
    if n == 0:
        return None, None, None, 'sampled'
    
    # For small lesions, use full matrix
    if n <= MAX_VOXELS_FOR_FULL:
        dist = cdist(identities, identities, metric='euclidean')
        C = np.exp(-(dist ** 2) / tau)
        potential = np.mean(C, axis=1)
        return C, potential, None, 'full'
    
    # For large lesions: sampling approach
    # Sample representative voxels
    np.random.seed(RANDOM_SEED)
    sample_size = min(SAMPLE_SIZE, n)
    sample_idx = np.random.choice(n, sample_size, replace=False)
    sample_identities = identities[sample_idx]
    
    # Compute compatibility between all voxels and samples
    # This is O(n * sample_size) instead of O(n²)
    dist_to_samples = cdist(identities, sample_identities, metric='euclidean')
    C_to_samples = np.exp(-(dist_to_samples ** 2) / tau)
    
    # For each voxel, compute its compatibility vector
    # The ecosystem space is now represented by these compatibility vectors
    ecosystem_vectors = C_to_samples
    
    # Compute approximate full compatibility using Nyström approximation
    # C_approx = C_to_samples @ C_samples_inv @ C_to_samples.T
    # But we only need statistics, not full matrix
    
    # Potential: mean compatibility to samples
    potential = np.mean(C_to_samples, axis=1)
    
    # For statistics, compute on sampled subset
    dist_samples = cdist(sample_identities, sample_identities, metric='euclidean')
    C_samples = np.exp(-(dist_samples ** 2) / tau)
    
    return ecosystem_vectors, potential, C_samples, 'sampled'

def compute_ecosystem_statistics_sampled(C, identities, mode, C_samples=None):
    """Compute statistics from sampled ecosystem space."""
    n = len(identities)
    if n == 0:
        return {}
    
    if mode == 'full' and C is not None:
        # Full matrix statistics
        mean_C = np.mean(C)
        C_norm = C / (np.sum(C) + 1e-8)
        entropy = -np.sum(C_norm * np.log(C_norm + 1e-8))
        
        if n <= 5000:
            try:
                eigvals = np.linalg.eigvalsh(C)
                spectral_radius = np.max(eigvals)
                spectral_gap = eigvals[-1] - eigvals[-2] if len(eigvals) > 1 else 0
            except:
                spectral_radius = 0
                spectral_gap = 0
        else:
            spectral_radius = 0
            spectral_gap = 0
        
        complexity = -np.sum(C * np.log(C + 1e-8)) / n
        
    else:
        # Sampled statistics
        # Use sample matrix for spectral properties
        if C_samples is not None:
            mean_C = np.mean(C_samples)
            C_norm = C_samples / (np.sum(C_samples) + 1e-8)
            entropy = -np.sum(C_norm * np.log(C_norm + 1e-8))
            
            try:
                eigvals = np.linalg.eigvalsh(C_samples)
                spectral_radius = np.max(eigvals)
                spectral_gap = eigvals[-1] - eigvals[-2] if len(eigvals) > 1 else 0
            except:
                spectral_radius = 0
                spectral_gap = 0
            
            complexity = -np.sum(C_samples * np.log(C_samples + 1e-8)) / len(C_samples)
        else:
            mean_C = 0
            entropy = 0
            spectral_radius = 0
            spectral_gap = 0
            complexity = 0
    
    return {
        "mean_compatibility": float(mean_C),
        "entropy": float(entropy),
        "spectral_radius": float(spectral_radius),
        "spectral_gap": float(spectral_gap),
        "complexity": float(complexity),
        "n_voxels": n,
        "mode": mode
    }

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("ECOSYSTEM SPACE FORMATION (Sampling-Optimized)")
    print("=" * 60)
    
    print("\n[1] Loading local identities...")
    data = load_identities()
    print(f"Loaded {len(data)} patients")
    
    print("\n[2] Constructing ecosystem spaces...")
    
    all_spaces = []
    
    for i, patient in enumerate(data):
        identities = np.array(patient["identities"])
        
        if len(identities) < 3:
            continue
        
        # Compute sampled ecosystem space
        C, potential, C_samples, mode = compute_ecosystem_space_sampled(identities, tau=1.0)
        
        # Statistics
        stats = compute_ecosystem_statistics_sampled(C, identities, mode, C_samples)
        
        patient_space = {
            "patient_id": patient["patient_id"],
            "n_voxels": len(identities),
            "mode": mode,
            "sample_size": SAMPLE_SIZE if mode == 'sampled' else len(identities),
            "statistics": stats,
            "feature_names": ["mu", "sigma", "g", "c", "b"]
        }
        
        # Store only if full matrix is small
        if mode == 'full' and C is not None and len(identities) <= MAX_VOXELS_FOR_FULL:
            patient_space["compatibility_matrix"] = C.tolist()
            patient_space["ecological_potential"] = potential.tolist()
        else:
            # Store sampled representation
            patient_space["compatibility_matrix"] = None
            patient_space["ecological_potential"] = potential.tolist() if potential is not None else None
        
        all_spaces.append(patient_space)
        
        if (i+1) % 5 == 0:
            print(f"  Processed {i+1}/{len(data)}")
    
    print(f"Processed {len(all_spaces)} patients")
    
    print("\n[3] Saving ecosystem spaces...")
    
    # Save summary
    summary_data = []
    for space in all_spaces:
        summary_data.append({
            "patient_id": space["patient_id"],
            "n_voxels": space["n_voxels"],
            "mode": space["mode"],
            "sample_size": space["sample_size"],
            "statistics": space["statistics"]
        })
    
    with open(OUTPUT_DIR / "ecosystem_spaces_summary.json", "w") as f:
        json.dump(summary_data, f, indent=2)
    
    with open(OUTPUT_DIR / "ecosystem_spaces.pkl", "wb") as f:
        pickle.dump(all_spaces, f)
    
    # Summary statistics
    if all_spaces:
        stats_summary = {
            "n_patients": len(all_spaces),
            "full_count": sum(1 for s in all_spaces if s["mode"] == "full"),
            "sampled_count": sum(1 for s in all_spaces if s["mode"] == "sampled"),
            "mean_compatibility": float(np.mean([s["statistics"]["mean_compatibility"] for s in all_spaces])),
            "mean_entropy": float(np.mean([s["statistics"]["entropy"] for s in all_spaces])),
            "mean_complexity": float(np.mean([s["statistics"]["complexity"] for s in all_spaces])),
            "sample_size_used": SAMPLE_SIZE,
            "output_dir": str(OUTPUT_DIR)
        }
        
        with open(OUTPUT_DIR / "summary.json", "w") as f:
            json.dump(stats_summary, f, indent=2)
        
        print(f"\nSummary:")
        print(f"  Patients: {len(all_spaces)}")
        print(f"  Full matrices: {stats_summary['full_count']}")
        print(f"  Sampled: {stats_summary['sampled_count']}")
        print(f"  Sample size: {SAMPLE_SIZE}")
        print(f"  Mean compatibility: {stats_summary['mean_compatibility']:.4f}")
        print(f"  Mean entropy: {stats_summary['mean_entropy']:.4f}")
    
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 60)