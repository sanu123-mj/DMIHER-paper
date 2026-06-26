#!/usr/bin/env python3
"""
lesion_preprocessing.py - Preprocess lesions for ecosystem analysis
"""

import numpy as np
import pickle
from pathlib import Path
import json
import warnings
from scipy.ndimage import zoom, binary_closing, binary_opening, label
from skimage.segmentation import clear_border
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
#=============================================================================

DATASET_PATH = Path("/Users/mubassirjavadmujeebpoduvanni/Downloads/dataset")
INPUT_DIR = DATASET_PATH / "lesion_data"
OUTPUT_DIR = DATASET_PATH / "123" / "results" / "preprocessed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# LOAD DATA
# ============================================================================

def load_lesion_data():
    with open(INPUT_DIR / "lesion_data.pkl", "rb") as f:
        data = pickle.load(f)
    return data

def load_full_patient_data():
    with open(INPUT_DIR / "lesion_data.json", "r") as f:
        return json.load(f)

# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================

def normalize_intensity(voxels):
    """Z-score normalize ADC values within lesion."""
    mean = np.mean(voxels)
    std = np.std(voxels)
    if std > 0:
        return (voxels - mean) / std
    return voxels

def normalize_intensity_robust(voxels):
    """Robust normalization using median and IQR."""
    median = np.median(voxels)
    q75, q25 = np.percentile(voxels, [75, 25])
    iqr = q75 - q25
    if iqr > 0:
        return (voxels - median) / iqr
    return voxels

def extract_lesion_region(adc, lesion_mask):
    """Extract lesion region with bounding box crop."""
    coords = np.argwhere(lesion_mask > 0)
    if len(coords) == 0:
        return None, None, None
    
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)
    
    # Add padding
    pad = 5
    min_coords = np.maximum(min_coords - pad, 0)
    max_coords = np.minimum(max_coords + pad, np.array(adc.shape) - 1)
    
    crop = adc[min_coords[0]:max_coords[0]+1, 
               min_coords[1]:max_coords[1]+1,
               min_coords[2]:max_coords[2]+1]
    
    mask_crop = lesion_mask[min_coords[0]:max_coords[0]+1,
                            min_coords[1]:max_coords[1]+1,
                            min_coords[2]:max_coords[2]+1]
    
    return crop, mask_crop, min_coords

def filter_small_components(mask, min_size=10):
    """Remove small connected components from lesion mask."""
    labeled, num = label(mask)
    cleaned = np.zeros_like(mask)
    
    for i in range(1, num + 1):
        if np.sum(labeled == i) >= min_size:
            cleaned[labeled == i] = 1
    
    return cleaned

def morphological_clean(mask, closing_iter=1, opening_iter=1):
    """Apply morphological cleaning to mask."""
    if closing_iter > 0:
        mask = binary_closing(mask, iterations=closing_iter)
    if opening_iter > 0:
        mask = binary_opening(mask, iterations=opening_iter)
    return mask.astype(np.int16)

def compute_spatial_features(voxels, coords):
    """Compute spatial features from lesion voxels."""
    if len(voxels) == 0:
        return {}
    
    # Center of mass
    center = np.mean(coords, axis=0)
    
    # Spread / dispersion
    distances = np.sqrt(np.sum((coords - center) ** 2, axis=1))
    
    return {
        "center": center.tolist(),
        "max_distance": float(np.max(distances)),
        "mean_distance": float(np.mean(distances)),
        "std_distance": float(np.std(distances)),
        "spread": float(np.std(distances))
    }

def compute_connectivity(mask):
    """Compute connectivity features."""
    labeled, num = label(mask)
    
    if num == 0:
        return {"num_components": 0, "largest_ratio": 0}
    
    sizes = [np.sum(labeled == i) for i in range(1, num + 1)]
    largest = max(sizes) if sizes else 0
    total = np.sum(mask)
    
    return {
        "num_components": int(num),
        "largest_ratio": float(largest / total) if total > 0 else 0,
        "component_sizes": [int(s) for s in sizes]
    }

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LESION PREPROCESSING")
    print("=" * 60)
    
    print("\n[1] Loading data...")
    patients_full = load_full_patient_data()
    print(f"Loaded {len(patients_full)} patients")
    
    print("\n[2] Preprocessing lesions...")
    
    processed = []
    
    for i, patient in enumerate(patients_full):
        # Load original ADC and lesion
        patient_id = patient["patient_id"]
        
        # Get ADC and lesion from full data (we need the arrays)
        # In production, you'd load the MHA files directly
        # For now, use the stored voxels
        lesion_voxels = np.array(patient["lesion_voxels"])
        lesion_coords = np.array(patient["lesion_coords"])
        
        if len(lesion_voxels) == 0:
            continue
        
        # Normalize intensity
        normalized = normalize_intensity(lesion_voxels)
        normalized_robust = normalize_intensity_robust(lesion_voxels)
        
        # Create binary mask from coords (approximate)
        shape = patient["shape"]
        mask = np.zeros(shape, dtype=np.int16)
        for coord in lesion_coords:
            mask[tuple(coord)] = 1
        
        # Morphological cleaning
        mask_cleaned = morphological_clean(mask, closing_iter=1, opening_iter=1)
        
        # Filter small components
        mask_filtered = filter_small_components(mask_cleaned, min_size=5)
        
        # Extract lesion region (crop)
        crop_adc, crop_mask, origin = extract_lesion_region(
            np.zeros(shape), mask_filtered
        )
        
        # Features
        spatial = compute_spatial_features(lesion_voxels, lesion_coords)
        connectivity = compute_connectivity(mask_filtered)
        
        processed_patient = {
            "patient_id": patient_id,
            "n_voxels_original": patient["n_voxels"],
            "n_voxels_cleaned": int(np.sum(mask_filtered)),
            "original_volume": patient["lesion_volume_mm3"],
            "cleaned_volume": float(np.sum(mask_filtered)),
            "mean_adc": float(np.mean(lesion_voxels)),
            "std_adc": float(np.std(lesion_voxels)),
            "mean_normalized": float(np.mean(normalized)),
            "std_normalized": float(np.std(normalized)),
            "mean_normalized_robust": float(np.mean(normalized_robust)),
            "std_normalized_robust": float(np.std(normalized_robust)),
            "spatial": spatial,
            "connectivity": connectivity,
            "normalized_voxels": normalized.tolist(),
            "normalized_robust_voxels": normalized_robust.tolist(),
            "coords": lesion_coords.tolist()
        }
        
        processed.append(processed_patient)
        
        if (i+1) % 10 == 0:
            print(f"  Processed {i+1}/{len(patients_full)}")
    
    print(f"Processed {len(processed)} patients")
    
    print("\n[3] Saving preprocessed data...")
    
    # Save as JSON
    with open(OUTPUT_DIR / "preprocessed_lesions.json", "w") as f:
        json.dump(processed, f, indent=2)
    
    # Save as pickle for numpy arrays
    import pickle
    with open(OUTPUT_DIR / "preprocessed_lesions.pkl", "wb") as f:
        pickle.dump(processed, f)
    
    # Save summary
    volumes_orig = [p["original_volume"] for p in processed]
    volumes_clean = [p["cleaned_volume"] for p in processed]
    
    summary = {
        "n_patients": len(processed),
        "mean_original_volume": float(np.mean(volumes_orig)),
        "std_original_volume": float(np.std(volumes_orig)),
        "mean_cleaned_volume": float(np.mean(volumes_clean)),
        "std_cleaned_volume": float(np.std(volumes_clean)),
        "mean_adc": float(np.mean([p["mean_adc"] for p in processed])),
        "std_adc": float(np.mean([p["std_adc"] for p in processed])),
        "output_dir": str(OUTPUT_DIR)
    }
    
    with open(OUTPUT_DIR / "preprocessing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary:")
    print(f"  Patients: {len(processed)}")
    print(f"  Mean original volume: {summary['mean_original_volume']:.2f} mm³")
    print(f"  Mean cleaned volume: {summary['mean_cleaned_volume']:.2f} mm³")
    print(f"  Mean ADC: {summary['mean_adc']:.2f}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 60)