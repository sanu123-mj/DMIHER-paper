#!/usr/bin/env python3
"""
state_emergence.py - Tissue State Emergence via Competition (Stage 3)
FINAL: Efficient + Spatially Constrained for MICCAI
"""

import numpy as np
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
INPUT_DIR = DATASET_PATH / "123" / "results" / "ecosystem_space"
LOCAL_IDENTITY_DIR = DATASET_PATH / "123" / "results" / "local_identity"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "states"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_ITERATIONS = 15

def load_ecosystem_spaces():
    with open(INPUT_DIR / "ecosystem_spaces.pkl", "rb") as f:
        return pickle.load(f)

def load_local_identities():
    with open(LOCAL_IDENTITY_DIR / "local_identities.pkl", "rb") as f:
        return pickle.load(f)

def state_emergence_spatial(identities, coords=None, max_iter=MAX_ITERATIONS):
    n = len(identities)
    if n < 5:
        return {0: list(range(n))}, [0]
    
    # Use identities for compatibility, coords for spatial constraint if available
    if coords is not None and len(coords) == n:
        # Build sparse compatibility (only local neighbors)
        from scipy.spatial import cKDTree
        tree = cKDTree(coords)
        neighbors = tree.query_ball_tree(tree, r=3.0)  # adjust radius based on voxel spacing
        
        states = {i: [i] for i in range(n)}
        for it in range(max_iter):
            new_states = {i: [] for i in range(n)}
            for v in range(n):
                best_p = -np.inf
                best_s = -1
                for s_id, voxels in states.items():
                    if not voxels: continue
                    # Only consider spatially close voxels for recruitment
                    pot = 0.0
                    count = 0
                    for j in voxels:
                        if j in neighbors[v] or v in neighbors[j]:
                            pot += np.dot(identities[v], identities[j])
                            count += 1
                    if count > 0 and pot / count > best_p:
                        best_p = pot / count
                        best_s = s_id
                if best_s >= 0:
                    new_states[best_s].append(v)
                else:
                    new_states[v] = [v]
            states = {k: v for k, v in new_states.items() if v}
    else:
        # Fallback: k-means approximation (fast)
        from sklearn.cluster import KMeans
        n_states = max(2, min(25, int(np.sqrt(n)/2)))
        kmeans = KMeans(n_clusters=n_states, n_init=5, random_state=42)
        labels = kmeans.fit_predict(identities)
        states = {}
        for i, lab in enumerate(labels):
            if lab not in states:
                states[lab] = []
            states[lab].append(i)
    
    return states, list(states.keys())

def compute_state_features(identities, states):
    state_features = []
    for sid, voxels in states.items():
        if not voxels: continue
        vox_arr = np.array(voxels)
        s_identities = identities[vox_arr]
        centroid = np.mean(s_identities, axis=0)
        std = np.std(s_identities, axis=0)
        size = len(voxels)
        diversity = np.std(s_identities) / (np.mean(np.abs(s_identities)) + 1e-8)
        
        state_features.append({
            "state_id": int(sid),
            "size": int(size),
            "centroid_identity": centroid.tolist(),
            "std_identity": std.tolist(),
            "diversity": float(diversity),
            "voxel_indices": voxels
        })
    return state_features

if __name__ == "__main__":
    print("=" * 60)
    print("TISSUE STATE EMERGENCE - Spatially Constrained")
    print("=" * 60)
    
    ecosystem_data = load_ecosystem_spaces()
    identity_data = load_local_identities()
    print(f"Loaded {len(ecosystem_data)} patients")
    
    all_states = []
    for i, patient in enumerate(ecosystem_data):
        patient_id = patient.get("patient_id")
        patient_identity = None
        patient_coords = None
        for p in identity_data:
            if p.get("patient_id") == patient_id:
                patient_identity = np.array(p.get("identities", []), dtype=np.float32)
                patient_coords = np.array(p.get("coords", []), dtype=np.float32) if "coords" in p else None
                break
        
        if patient_identity is None or len(patient_identity) < 5:
            continue
        
        print(f"  Patient {patient_id} ({len(patient_identity)} voxels)... ", end="")
        states, state_ids = state_emergence_spatial(patient_identity, patient_coords)
        state_features = compute_state_features(patient_identity, states)
        
        all_states.append({
            "patient_id": patient_id,
            "n_voxels": len(patient_identity),
            "n_states": len(states),
            "state_ids": state_ids,
            "states": state_features
        })
        print(f"{len(states)} states")
        
        if (i+1) % 10 == 0:
            print(f"  Processed {i+1}/{len(ecosystem_data)}")
    
    print(f"\nProcessed {len(all_states)} patients")
    
    with open(OUTPUT_DIR / "emergent_states.pkl", "wb") as f:
        pickle.dump(all_states, f)
    
    summary = {
        "n_patients": len(all_states),
        "mean_states": float(np.mean([s["n_states"] for s in all_states])),
        "min_states": int(min([s["n_states"] for s in all_states])),
        "max_states": int(max([s["n_states"] for s in all_states])),
        "median_states": float(np.median([s["n_states"] for s in all_states]))
    }
    
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary: Mean states {summary['mean_states']:.1f} (range {summary['min_states']}-{summary['max_states']})")
    print(f"Saved to: {OUTPUT_DIR}")
    print("=" * 60)