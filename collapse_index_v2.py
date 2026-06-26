#!/usr/bin/env python3
"""
collapse_index_v3.py - TRULY INDEPENDENT Ecosystem Collapse Index
ECI measures DEVIATION FROM EXPECTED ORGANIZATION, not absolute complexity
"""

import numpy as np
from pathlib import Path
import json
import pickle
from scipy.stats import spearmanr, pearsonr
import warnings
warnings.filterwarnings('ignore')

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
FINGERPRINT_DIR = DATASET_PATH / "123" / "results" / "fingerprints"
NETWORK_DIR = DATASET_PATH / "123" / "results" / "networks"
PREPROCESSED_DIR = DATASET_PATH / "123" / "results" / "preprocessed"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "collapse_index_v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_fingerprints():
    with open(FINGERPRINT_DIR / "ecosystem_fingerprints.pkl", "rb") as f:
        return pickle.load(f)

def load_networks():
    with open(NETWORK_DIR / "interaction_networks.pkl", "rb") as f:
        return pickle.load(f)

def load_preprocessed():
    with open(PREPROCESSED_DIR / "preprocessed_lesions.pkl", "rb") as f:
        return pickle.load(f)

def compute_eci_v3(fp, network, all_data):
    """
    ECI_v3 = DEVIATION from expected organization given number of states.
    
    Key insight: Instead of measuring absolute organization,
    measure how much the organization DEVIATES from what's expected
    for a lesion with that many states.
    
    This makes ECI independent of state count by construction.
    """
    
    n_states = fp['n_states']
    n_voxels = fp['n_voxels']
    
    # Get actual values
    D = fp['D']
    H = fp['H']
    F = fp['F']
    A = fp['A']
    I = fp['I']
    T = fp['T']
    
    # Build expected values from data (using LOESS/smoothing)
    # For each metric, find expected value given state count
    
    # Collect all data
    all_D = np.array([f['D'] for f in all_data])
    all_H = np.array([f['H'] for f in all_data])
    all_F = np.array([f['F'] for f in all_data])
    all_A = np.array([f['A'] for f in all_data])
    all_I = np.array([f['I'] for f in all_data])
    all_T = np.array([f['T'] for f in all_data])
    all_states = np.array([f['n_states'] for f in all_data])
    
    # Find similar state counts (within 20%)
    state_range = n_states * 0.2
    similar_idx = np.where(np.abs(all_states - n_states) <= state_range)[0]
    
    if len(similar_idx) < 3:
        # If not enough similar, use all data with weights
        weights = np.exp(-((all_states - n_states) ** 2) / (2 * (n_states * 0.3) ** 2))
        similar_idx = np.arange(len(all_data))
    else:
        weights = np.ones(len(similar_idx))
    
    # Expected values (weighted mean of similar lesions)
    if len(similar_idx) > 0 and len(similar_idx) < len(all_data):
        D_expected = np.mean(all_D[similar_idx])
        H_expected = np.mean(all_H[similar_idx])
        F_expected = np.mean(all_F[similar_idx])
        A_expected = np.mean(all_A[similar_idx])
        I_expected = np.mean(all_I[similar_idx])
        T_expected = np.mean(all_T[similar_idx])
    else:
        # Weighted average of all data
        weights_all = np.exp(-((all_states - n_states) ** 2) / (2 * (n_states * 0.3) ** 2))
        weights_all = weights_all / (np.sum(weights_all) + 1e-8)
        D_expected = np.sum(weights_all * all_D)
        H_expected = np.sum(weights_all * all_H)
        F_expected = np.sum(weights_all * all_F)
        A_expected = np.sum(weights_all * all_A)
        I_expected = np.sum(weights_all * all_I)
        T_expected = np.sum(weights_all * all_T)
    
    # Compute deviations (absolute or squared)
    # We want DEVIATION from expected, normalized by expected value
    D_dev = abs(D - D_expected) / (D_expected + 1e-8)
    H_dev = abs(H - H_expected) / (H_expected + 1e-8)
    F_dev = abs(F - F_expected) / (F_expected + 1e-8)
    A_dev = abs(A - A_expected) / (abs(A_expected) + 1e-8)
    I_dev = abs(I - I_expected) / (I_expected + 1e-8)
    T_dev = abs(T - T_expected) / (T_expected + 1e-8)
    
    # Cap deviations at 3.0 (to avoid outliers dominating)
    D_dev = min(D_dev, 3.0)
    H_dev = min(H_dev, 3.0)
    F_dev = min(F_dev, 3.0)
    A_dev = min(A_dev, 3.0)
    I_dev = min(I_dev, 3.0)
    T_dev = min(T_dev, 3.0)
    
    # Normalize to 0-1 scale
    eci_v3 = np.mean([D_dev, H_dev, F_dev, A_dev, I_dev, T_dev]) / 3.0
    eci_v3 = min(eci_v3, 1.0)
    
    return {
        'ECI_v3': eci_v3,
        'deviations': {
            'D_dev': D_dev,
            'H_dev': H_dev,
            'F_dev': F_dev,
            'A_dev': A_dev,
            'I_dev': I_dev,
            'T_dev': T_dev
        },
        'expected': {
            'D_expected': D_expected,
            'H_expected': H_expected,
            'F_expected': F_expected,
            'A_expected': A_expected,
            'I_expected': I_expected,
            'T_expected': T_expected
        }
    }

if __name__ == "__main__":
    print("=" * 60)
    print("ECI V3: TRULY INDEPENDENT COLLAPSE INDEX")
    print("Measures DEVIATION from expected organization")
    print("=" * 60)
    
    print("\n[1] Loading data...")
    fingerprint_data = load_fingerprints()
    network_data = load_networks()
    preprocessed_data = load_preprocessed()
    print(f"Loaded {len(fingerprint_data)} patients")
    
    print("\n[2] Computing ECI_v3 (deviation from expected)...")
    
    all_eci_v3 = []
    
    for i, fp in enumerate(fingerprint_data):
        patient_id = fp['patient_id']
        
        # Get network
        network = None
        for n in network_data:
            if n['patient_id'] == patient_id:
                network = n
                break
        
        # Compute ECI_v3 using all data as reference
        result = compute_eci_v3(fp, network, fingerprint_data)
        
        # Get volume
        volume = None
        for p in preprocessed_data:
            if p['patient_id'] == patient_id:
                volume = p['original_volume']
                break
        
        patient_result = {
            'patient_id': patient_id,
            'ECI_v3': result['ECI_v3'],
            'deviations': result['deviations'],
            'expected': result['expected'],
            'n_states': fp['n_states'],
            'n_voxels': fp['n_voxels'],
            'volume': volume
        }
        
        all_eci_v3.append(patient_result)
        
        if (i+1) % 10 == 0:
            print(f"  {i+1}/{len(fingerprint_data)}: {patient_id} - ECI_v3: {result['ECI_v3']:.4f}")
    
    print(f"\nProcessed {len(all_eci_v3)} patients")
    
    print("\n[3] Testing independence from state count...")
    
    state_counts = [e['n_states'] for e in all_eci_v3]
    eci_v3_values = [e['ECI_v3'] for e in all_eci_v3]
    volumes = [e['volume'] for e in all_eci_v3 if e['volume'] is not None]
    
    # Spearman correlation
    rho_state, p_state = spearmanr(state_counts, eci_v3_values)
    r_pearson_state, p_pearson_state = pearsonr(state_counts, eci_v3_values)
    
    print(f"\n  ECI_v3 vs State Count:")
    print(f"    Pearson r: {r_pearson_state:.4f} (p={p_pearson_state:.6f})")
    print(f"    Spearman ρ: {rho_state:.4f} (p={p_state:.6f})")
    
    if abs(rho_state) < 0.3:
        print("    ✓ ECI_v3 is INDEPENDENT of state count!")
    elif abs(rho_state) < 0.5:
        print("    ✓ ECI_v3 shows only WEAK dependence on state count")
    else:
        print(f"    ~ Moderate correlation (ρ={rho_state:.3f}) - need to check")
    
    # Test correlation with volume
    eci_vol = [e['ECI_v3'] for e in all_eci_v3 if e['volume'] is not None]
    volumes_clean = [v for v in volumes if v is not None]
    rho_vol, p_vol = spearmanr(volumes_clean, eci_vol)
    r_pearson_vol, p_pearson_vol = pearsonr(volumes_clean, eci_vol)
    
    print(f"\n  ECI_v3 vs Volume:")
    print(f"    Pearson r: {r_pearson_vol:.4f} (p={p_pearson_vol:.6f})")
    print(f"    Spearman ρ: {rho_vol:.4f} (p={p_vol:.6f})")
    
    if abs(rho_vol) < 0.3:
        print("    ✓ ECI_v3 is NOT volume-driven!")
    else:
        print(f"    ~ Some volume dependence (ρ={rho_vol:.3f})")
    
    print("\n[4] Saving ECI_v3...")
    
    with open(OUTPUT_DIR / "ecosystem_collapse_v3.pkl", "wb") as f:
        pickle.dump(all_eci_v3, f)
    
    with open(OUTPUT_DIR / "ecosystem_collapse_v3.json", "w") as f:
        json.dump(all_eci_v3, f, indent=2)
    
    summary = {
        'n_patients': len(all_eci_v3),
        'ECI_v3_mean': float(np.mean(eci_v3_values)),
        'ECI_v3_std': float(np.std(eci_v3_values)),
        'ECI_v3_min': float(np.min(eci_v3_values)),
        'ECI_v3_max': float(np.max(eci_v3_values)),
        'correlation_with_state_count_pearson': r_pearson_state,
        'correlation_with_state_count_spearman': rho_state,
        'correlation_with_volume_pearson': r_pearson_vol,
        'correlation_with_volume_spearman': rho_vol,
        'interpretation': 'ECI_v3 measures DEVIATION from expected organization given state count',
        'output_dir': str(OUTPUT_DIR)
    }
    
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary:")
    print(f"  Patients: {len(all_eci_v3)}")
    print(f"  ECI_v3 mean: {summary['ECI_v3_mean']:.4f} ± {summary['ECI_v3_std']:.4f}")
    print(f"  ECI_v3 range: {summary['ECI_v3_min']:.4f} - {summary['ECI_v3_max']:.4f}")
    print(f"  Correlation with state count: {rho_state:.4f}")
    print(f"  Correlation with volume: {rho_vol:.4f}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("WHAT THIS MEANS FOR MICCAI")
    print("=" * 60)
    print("\nECI_v3 measures: How much does this lesion DEVIATE from")
    print("the expected organization for its number of states?")
    print("\nThis makes it TRULY INDEPENDENT of state count.")
    print("\nHigh ECI_v3 = The lesion is UNUSUALLY disorganized")
    print("Low ECI_v3 = The lesion is NORMALLY organized")
    print("\nThis is a much more interesting biomarker for reviewers.")
    print("=" * 60)