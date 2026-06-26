#!/usr/bin/env python3
"""
data_loader.py - Load BONBID-HIE data and extract lesion volumes
"""

import numpy as np
import nibabel as nib
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

try:
    import SimpleITK as sitk
    HAS_SIMPLEITK = True
except ImportError:
    HAS_SIMPLEITK = False
    print("ERROR: SimpleITK required. Run: pip install SimpleITK")
    exit(1)

# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
BONBID_PATH = DATASET_PATH / "BONBID2023_Train"
OUTPUT_DIR = DATASET_PATH / "lesion_data"

# ============================================================================
# LOAD MHA FILES
# ============================================================================

def load_mha(filepath):
    img = sitk.ReadImage(str(filepath))
    data = sitk.GetArrayFromImage(img)
    data = np.transpose(data, (2, 1, 0))
    return data, img.GetOrigin(), img.GetSpacing()

def load_bonbid_patients():
    adc_dir = BONBID_PATH / "1ADC_ss"
    lesion_dir = BONBID_PATH / "3LABEL"
    patients = []
    
    for adc_path in adc_dir.glob("MGHNICU_*-VISIT_01-ADC_ss.mha"):
        patient_id = adc_path.stem.replace("-VISIT_01-ADC_ss", "").replace("MGHNICU_", "")
        lesion_path = lesion_dir / f"MGHNICU_{patient_id}-VISIT_01_lesion.mha"
        
        try:
            adc_data, _, _ = load_mha(adc_path)
            
            if lesion_path.exists():
                lesion_data, _, _ = load_mha(lesion_path)
                has_lesion = bool(np.any(lesion_data > 0))
            else:
                lesion_data = np.zeros_like(adc_data)
                has_lesion = False
            
            patients.append({
                "id": patient_id,
                "adc": adc_data,
                "lesion": lesion_data,
                "has_lesion": has_lesion,
                "shape": adc_data.shape
            })
        except Exception as e:
            print(f"Error loading {patient_id}: {e}")
    
    return patients

# ============================================================================
# EXTRACT LESION VOLUMES
# ============================================================================

def extract_lesion_voxels(adc, lesion_mask):
    """Extract all voxels inside lesion mask with their coordinates."""
    
    lesion_coords = np.argwhere(lesion_mask > 0)
    lesion_voxels = adc[lesion_mask > 0]
    
    return lesion_voxels, lesion_coords

def extract_lesion_bbox(lesion_mask):
    """Extract bounding box around lesion."""
    coords = np.argwhere(lesion_mask > 0)
    if len(coords) == 0:
        return None
    
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)
    
    return {
        "min": min_coords.tolist(),
        "max": max_coords.tolist(),
        "size": (max_coords - min_coords + 1).tolist()
    }

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("DATA LOADER: BONBID-HIE Lesion Extraction")
    print("=" * 60)
    
    if not BONBID_PATH.exists():
        print(f"ERROR: BONBID2023_Train not found at {BONBID_PATH}")
        exit(1)
    
    print(f"\n[1] Loading patients from: {BONBID_PATH}")
    patients = load_bonbid_patients()
    print(f"Found {len(patients)} patients")
    
    patients_with_lesion = [p for p in patients if p["has_lesion"]]
    print(f"Patients with lesion: {len(patients_with_lesion)}")
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    print("\n[2] Extracting lesion volumes...")
    
    all_patients = []
    
    for i, patient in enumerate(patients_with_lesion):
        adc = patient["adc"]
        lesion = patient["lesion"]
        
        lesion_voxels, lesion_coords = extract_lesion_voxels(adc, lesion)
        bbox = extract_lesion_bbox(lesion)
        
        patient_data = {
            "patient_id": patient["id"],
            "n_voxels": len(lesion_voxels),
            "lesion_volume_mm3": len(lesion_voxels) * 1.0,
            "mean_adc": float(np.mean(lesion_voxels)),
            "std_adc": float(np.std(lesion_voxels)),
            "bbox": bbox,
            "shape": patient["shape"],
            "lesion_voxels": lesion_voxels.tolist(),
            "lesion_coords": lesion_coords.tolist()
        }
        
        all_patients.append(patient_data)
        
        if (i+1) % 10 == 0:
            print(f"  Processed {i+1}/{len(patients_with_lesion)}")
    
    print(f"Processed {len(all_patients)} patients with lesions")
    
    print("\n[3] Saving data...")
    
    # Save full dataset as JSON
    with open(OUTPUT_DIR / "lesion_data.json", "w") as f:
        json.dump(all_patients, f, indent=2)
    
    # Save as pickle for numpy arrays with different lengths
    import pickle
    all_voxels = []
    all_coords = []
    all_ids = []
    all_volumes = []
    all_means = []
    all_stds = []
    
    for p in all_patients:
        all_voxels.append(np.array(p["lesion_voxels"]))
        all_coords.append(np.array(p["lesion_coords"]))
        all_ids.append(p["patient_id"])
        all_volumes.append(p["lesion_volume_mm3"])
        all_means.append(p["mean_adc"])
        all_stds.append(p["std_adc"])
    
    # Save as pickle (handles variable length arrays)
    with open(OUTPUT_DIR / "lesion_data.pkl", "wb") as f:
        pickle.dump({
            "voxels": all_voxels,
            "coords": all_coords,
            "ids": all_ids,
            "volumes": all_volumes,
            "means": all_means,
            "stds": all_stds
        }, f)
    
    # Save summary statistics as numpy (fixed length)
    np.save(OUTPUT_DIR / "patient_ids.npy", np.array(all_ids))
    np.save(OUTPUT_DIR / "lesion_volumes.npy", np.array(all_volumes))
    np.save(OUTPUT_DIR / "mean_adc.npy", np.array(all_means))
    np.save(OUTPUT_DIR / "std_adc.npy", np.array(all_stds))
    
    summary = {
        "total_patients": len(patients),
        "patients_with_lesion": len(patients_with_lesion),
        "mean_lesion_volume": float(np.mean(all_volumes)) if all_volumes else 0,
        "std_lesion_volume": float(np.std(all_volumes)) if all_volumes else 0,
        "min_lesion_volume": float(np.min(all_volumes)) if all_volumes else 0,
        "max_lesion_volume": float(np.max(all_volumes)) if all_volumes else 0,
        "mean_adc": float(np.mean(all_means)) if all_means else 0,
        "std_adc": float(np.mean(all_stds)) if all_stds else 0,
        "output_dir": str(OUTPUT_DIR)
    }
    
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary:")
    print(f"  Patients with lesions: {len(patients_with_lesion)}")
    if all_volumes:
        print(f"  Mean volume: {summary['mean_lesion_volume']:.2f} mm³")
        print(f"  Volume range: {summary['min_lesion_volume']:.2f} - {summary['max_lesion_volume']:.2f} mm³")
        print(f"  Mean ADC: {summary['mean_adc']:.2f}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 60)