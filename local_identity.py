#!/usr/bin/env python3
"""
local_identity.py - Local Tissue Identity Construction (Stage 1)
"""

import numpy as np
from pathlib import Path
import json
import pickle
from scipy.ndimage import convolve, gaussian_filter, sobel
from scipy.spatial import cKDTree
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
INPUT_DIR = DATASET_PATH / "123" / "results" / "preprocessed"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "local_identity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# LOAD PREPROCESSED DATA
# ============================================================================

def load_preprocessed():
    with open(INPUT_DIR / "preprocessed_lesions.pkl", "rb") as f:
        data = pickle.load(f)
    return data

# ============================================================================
# LOCAL IDENTITY FEATURES
# ============================================================================

def compute_local_intensity(voxels, coords, radius=3):
    """Compute local mean and std within radius."""
    n = len(voxels)
    if n == 0:
        return np.array([]), np.array([])
    
    tree = cKDTree(coords)
    local_means = np.zeros(n)
    local_stds = np.zeros(n)
    
    for i in range(n):
        neighbors = tree.query_ball_point(coords[i], radius)
        if len(neighbors) > 1:
            local_means[i] = np.mean(voxels[neighbors])
            local_stds[i] = np.std(voxels[neighbors])
        else:
            local_means[i] = voxels[i]
            local_stds[i] = 0
    
    return local_means, local_stds

def compute_directional_response(voxels, coords, shape):
    """Compute local directional response using Sobel filters."""
    # Create 3D volume
    vol = np.zeros(shape)
    for idx, coord in enumerate(coords):
        vol[tuple(coord)] = voxels[idx]
    
    # Sobel gradients
    grad_x = sobel(vol, axis=0)
    grad_y = sobel(vol, axis=1)
    grad_z = sobel(vol, axis=2)
    
    # Magnitude and direction
    magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
    
    # Extract at lesion positions
    directions = np.array([magnitude[tuple(coord)] for coord in coords])
    
    return directions

def compute_continuity(voxels, coords, radius=3):
    """Compute local continuity (smoothness) of neighborhood."""
    n = len(voxels)
    if n == 0:
        return np.array([])
    
    tree = cKDTree(coords)
    continuity = np.zeros(n)
    
    for i in range(n):
        neighbors = tree.query_ball_point(coords[i], radius)
        if len(neighbors) > 2:
            # Variance of neighbors as measure of discontinuity
            neighbor_vals = voxels[neighbors]
            continuity[i] = np.exp(-np.std(neighbor_vals))
        else:
            continuity[i] = 1.0
    
    return continuity

def compute_boundary_tension(voxels, coords, shape, radius=2):
    """Compute boundary interaction strength."""
    vol = np.zeros(shape)
    for idx, coord in enumerate(coords):
        vol[tuple(coord)] = 1
    
    # Distance transform to boundary
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(vol)
    
    # Boundary tension: inverse distance with gradient
    tension = np.zeros(len(coords))
    for i, coord in enumerate(coords):
        d = dist[tuple(coord)]
        if d == 0:
            tension[i] = 1.0  # On boundary
        else:
            tension[i] = 1.0 / (1.0 + d)
    
    return tension

def compute_neighborhood_stability(voxels, coords, radius=3):
    """Compute local stability based on gradient of neighborhood."""
    n = len(voxels)
    if n == 0:
        return np.array([])
    
    tree = cKDTree(coords)
    stability = np.zeros(n)
    
    for i in range(n):
        neighbors = tree.query_ball_point(coords[i], radius)
        if len(neighbors) > 3:
            # Stability = inverse of local gradient
            neighbor_vals = voxels[neighbors]
            grad = np.std(neighbor_vals) / (np.mean(neighbor_vals) + 1e-8)
            stability[i] = np.exp(-grad)
        else:
            stability[i] = 1.0
    
    return stability

# ============================================================================
# BUILD LOCAL IDENTITY VECTOR
# ============================================================================

def build_local_identity(voxels, coords, shape):
    """
    Build L_i = [mu_i, sigma_i, g_i, c_i, b_i]
    where:
    - mu_i: local mean intensity
    - sigma_i: local heterogeneity
    - g_i: local directional response
    - c_i: neighborhood continuity
    - b_i: boundary interaction strength
    """
    
    if len(voxels) == 0:
        return np.array([])
    
    # Compute features
    mu, sigma = compute_local_intensity(voxels, coords, radius=3)
    g = compute_directional_response(voxels, coords, shape)
    c = compute_continuity(voxels, coords, radius=3)
    b = compute_boundary_tension(voxels, coords, shape, radius=2)
    
    # Stack into identity vectors
    identities = np.column_stack([mu, sigma, g, c, b])
    
    return identities

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LOCAL TISSUE IDENTITY CONSTRUCTION")
    print("=" * 60)
    
    print("\n[1] Loading preprocessed data...")
    data = load_preprocessed()
    print(f"Loaded {len(data)} patients")
    
    print("\n[2] Computing local identities...")
    
    all_identities = []
    
    for i, patient in enumerate(data):
        voxels = np.array(patient["normalized_voxels"])
        coords = np.array(patient["coords"])
        shape = (202, 274, 217)  # Standard BONBID shape
        
        if len(voxels) < 5:
            continue
        
        identities = build_local_identity(voxels, coords, shape)
        
        patient_result = {
            "patient_id": patient["patient_id"],
            "n_voxels": len(voxels),
            "identities": identities.tolist(),
            "mean_identity": np.mean(identities, axis=0).tolist(),
            "std_identity": np.std(identities, axis=0).tolist(),
            "feature_names": ["mu", "sigma", "g", "c", "b"]
        }
        
        all_identities.append(patient_result)
        
        if (i+1) % 10 == 0:
            print(f"  Processed {i+1}/{len(data)}")
    
    print(f"Processed {len(all_identities)} patients")
    
    print("\n[3] Saving local identities...")
    
    with open(OUTPUT_DIR / "local_identities.pkl", "wb") as f:
        pickle.dump(all_identities, f)
    
    with open(OUTPUT_DIR / "local_identities.json", "w") as f:
        json.dump(all_identities, f, indent=2)
    
    # Summary
    summary = {
        "n_patients": len(all_identities),
        "feature_dim": 5,
        "features": ["mu (local mean)", "sigma (local std)", "g (directional)", "c (continuity)", "b (boundary)"],
        "output_dir": str(OUTPUT_DIR)
    }
    
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary:")
    print(f"  Patients: {len(all_identities)}")
    print(f"  Feature dimension: {summary['feature_dim']}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 60)