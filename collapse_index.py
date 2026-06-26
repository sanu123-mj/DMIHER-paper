#!/usr/bin/env python3
"""
collapse_index.py - Ecosystem Collapse Index (Stage 6)
ECI = alpha*D + beta*H + chi*F + delta*A + eta*I + kappa*T
"""

import numpy as np
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
FINGERPRINT_DIR = DATASET_PATH / "123" / "results" / "fingerprints"
PREPROCESSED_DIR = DATASET_PATH / "123" / "results" / "preprocessed"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "collapse_index"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_fingerprints():
    with open(FINGERPRINT_DIR / "ecosystem_fingerprints.pkl", "rb") as f:
        return pickle.load(f)

def load_preprocessed():
    with open(PREPROCESSED_DIR / "preprocessed_lesions.pkl", "rb") as f:
        return pickle.load(f)

def compute_eci(fingerprint, weights=None):
    """
    ECI = alpha*D + beta*H + chi*F + delta*A + eta*I + kappa*T
    Higher ECI = more collapsed ecosystem
    Lower ECI = more structured ecosystem
    """
    if weights is None:
        # Normalize each component to have similar scale
        alpha = 0.1
        beta = 0.3
        chi = 0.001
        delta = 1.0
        eta = 1.0
        kappa = 0.1
    else:
        alpha, beta, chi, delta, eta, kappa = weights
    
    D = fingerprint["D"]
    H = fingerprint["H"]
    F = fingerprint["F"]
    A = fingerprint["A"]
    I = fingerprint["I"]
    T = fingerprint["T"]
    
    eci = alpha*D + beta*H + chi*F + delta*A + eta*(1-I) + kappa*(T/10)
    
    return float(eci)

def compute_eci_normalized(fingerprint):
    """Compute ECI with normalized components (0-1 scale)."""
    # Normalize each component to 0-1 range using min-max from data
    # Using approximate ranges from observed data
    D_norm = fingerprint["D"] / 35.0
    H_norm = fingerprint["H"] / 8.0
    F_norm = min(fingerprint["F"] / 1000.0, 1.0)
    A_norm = (fingerprint["A"] + 0.2) / 1.0  # A ranges from -0.1 to 0.87
    I_norm = 1.0 - fingerprint["I"]  # Higher I = more structured = lower collapse
    T_norm = fingerprint["T"] / 20.0
    
    # Weighted sum (equal weights for simplicity)
    eci = (D_norm + H_norm + F_norm + A_norm + I_norm + T_norm) / 6.0
    
    return float(eci)

if __name__ == "__main__":
    print("=" * 60)
    print("ECOSYSTEM COLLAPSE INDEX (ECI)")
    print("=" * 60)
    
    print("\n[1] Loading fingerprints...")
    fingerprint_data = load_fingerprints()
    preprocessed_data = load_preprocessed()
    print(f"Loaded {len(fingerprint_data)} patients")
    
    print("\n[2] Computing ECI...")
    
    all_eci = []
    
    for i, fp in enumerate(fingerprint_data):
        patient_id = fp["patient_id"]
        
        # Get lesion volume
        volume = None
        for p in preprocessed_data:
            if p["patient_id"] == patient_id:
                volume = p["original_volume"]
                break
        
        # Compute ECI
        eci = compute_eci(fp)
        eci_norm = compute_eci_normalized(fp)
        
        result = {
            "patient_id": patient_id,
            "ECI": eci,
            "ECI_normalized": eci_norm,
            "n_states": fp["n_states"],
            "n_voxels": fp["n_voxels"],
            "lesion_volume": volume,
            "fingerprint": fp["fingerprint"]
        }
        
        all_eci.append(result)
        
        print(f"  {i+1}/{len(fingerprint_data)}: {patient_id} - ECI: {eci:.4f}, ECI_norm: {eci_norm:.4f}, Volume: {volume if volume else 'N/A'}")
    
    print(f"\nProcessed {len(all_eci)} patients")
    
    print("\n[3] Saving ECI results...")
    
    with open(OUTPUT_DIR / "collapse_index.pkl", "wb") as f:
        pickle.dump(all_eci, f)
    
    with open(OUTPUT_DIR / "collapse_index.json", "w") as f:
        json.dump(all_eci, f, indent=2)
    
    # Summary
    eci_values = [e["ECI"] for e in all_eci]
    eci_norm_values = [e["ECI_normalized"] for e in all_eci]
    volumes = [e["lesion_volume"] for e in all_eci if e["lesion_volume"] is not None]
    
    summary = {
        "n_patients": len(all_eci),
        "ECI_mean": float(np.mean(eci_values)),
        "ECI_std": float(np.std(eci_values)),
        "ECI_min": float(np.min(eci_values)),
        "ECI_max": float(np.max(eci_values)),
        "ECI_norm_mean": float(np.mean(eci_norm_values)),
        "ECI_norm_std": float(np.std(eci_norm_values)),
        "ECI_norm_min": float(np.min(eci_norm_values)),
        "ECI_norm_max": float(np.max(eci_norm_values)),
        "volume_mean": float(np.mean(volumes)) if volumes else None,
        "volume_std": float(np.std(volumes)) if volumes else None,
        "output_dir": str(OUTPUT_DIR)
    }
    
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary:")
    print(f"  Patients: {len(all_eci)}")
    print(f"  ECI mean: {summary['ECI_mean']:.4f} ± {summary['ECI_std']:.4f}")
    print(f"  ECI range: {summary['ECI_min']:.4f} - {summary['ECI_max']:.4f}")
    print(f"  ECI_norm mean: {summary['ECI_norm_mean']:.4f} ± {summary['ECI_norm_std']:.4f}")
    print(f"  ECI_norm range: {summary['ECI_norm_min']:.4f} - {summary['ECI_norm_max']:.4f}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 60)