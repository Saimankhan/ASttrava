"""Deterministic terrain morphology & candidate circular-feature analysis.

Pure NumPy + SciPy implementations of:
- Surface roughness patterns (local RMS deviation over 5x5 and 11x11 windows).
- Gradient & slope distribution (Sobel magnitude statistics + 16-bin histogram).
- Morphological granulometry (opening & closing response ratios capturing
  structural scale of ridges, pits, and plateaus).
- Candidate crater-like / circular feature detection via multi-scale
  Laplacian-of-Gaussian (LoG) response + Otsu thresholding + connected-component
  circularity filtering. Strictly labeled as *candidate circular features*
  (not confirmed impact craters without independent geological validation).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from src.compute import dip


def analyze_morphology(gray: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Extract deterministic terrain morphology and candidate circular-feature descriptors."""
    valid = np.isfinite(gray) if mask is None else (np.isfinite(gray) & mask.astype(bool))
    h, w = gray.shape
    if not np.any(valid) or h < 8 or w < 8:
        return {
            "roughness_rms_w5": 0.0,
            "roughness_rms_w11": 0.0,
            "gradient_mean": 0.0,
            "gradient_std": 0.0,
            "gradient_p90": 0.0,
            "gradient_hist": [0.0] * 16,
            "morph_open_ratio": 0.0,
            "morph_close_ratio": 0.0,
            "candidate_circular_features": {
                "count": 0,
                "density_per_10k_px": 0.0,
                "mean_circularity": 0.0,
                "mean_radius_px": 0.0,
                "note": "Candidate circular/crater-like features only; not independently validated impact craters.",
            },
        }

    fill = float(np.mean(gray[valid]))
    clean = np.where(valid, np.clip(gray.astype(np.float64), 0.0, 255.0), fill)

    # 1. Surface roughness patterns (RMS deviation around local mean)
    def _rms_roughness(win: int) -> float:
        local_mean = ndimage.uniform_filter(clean, size=win, mode="nearest")
        diff = (clean - local_mean)[valid]
        return float(np.sqrt(np.mean(diff * diff))) / 255.0

    rough_5 = _rms_roughness(5)
    rough_11 = _rms_roughness(11)

    # 2. Gradient / slope distribution
    gx = ndimage.sobel(clean, axis=1) / 8.0
    gy = ndimage.sobel(clean, axis=0) / 8.0
    mag = np.hypot(gx, gy)
    mag_v = mag[valid]
    grad_mean = float(np.mean(mag_v)) / 255.0
    grad_std = float(np.std(mag_v)) / 255.0
    grad_p90 = float(np.percentile(mag_v, 90)) / 255.0
    # Normalized 16-bin gradient distribution (clipped at 128 intensity/px)
    g_counts, _ = np.histogram(np.clip(mag_v, 0.0, 128.0), bins=16, range=(0.0, 128.0))
    g_sum = float(g_counts.sum())
    g_hist = [round(float(c) / g_sum, 6) for c in g_counts] if g_sum > 0 else [0.0] * 16

    # 3. Morphological granulometry (grayscale opening & closing residual ratios)
    opened = ndimage.grey_opening(clean, size=(5, 5))
    closed = ndimage.grey_closing(clean, size=(5, 5))
    open_resid = float(np.mean(np.abs(clean - opened)[valid])) / 255.0
    close_resid = float(np.mean(np.abs(closed - clean)[valid])) / 255.0

    # 4. Candidate crater-like / circular feature detection (multi-scale LoG blobs)
    circular_info = detect_candidate_circular_features(clean, valid)

    return {
        "roughness_rms_w5": round(rough_5, 6),
        "roughness_rms_w11": round(rough_11, 6),
        "gradient_mean": round(grad_mean, 6),
        "gradient_std": round(grad_std, 6),
        "gradient_p90": round(grad_p90, 6),
        "gradient_hist": g_hist,
        "morph_open_ratio": round(open_resid, 6),
        "morph_close_ratio": round(close_resid, 6),
        "candidate_circular_features": circular_info,
    }


def detect_candidate_circular_features(
    clean_gray: np.ndarray,
    valid: np.ndarray,
) -> dict[str, Any]:
    """Detect candidate circular/crater-like dark-or-bright blobs via LoG + circularity.

    Returns counts, area density, mean circularity, and mean equivalent radius.
    These are morphological *candidates* only, not confirmed geological craters.
    """
    # Scale-normalized LoG response across two scales (fine and medium pits/domes)
    log_s1 = np.abs(ndimage.gaussian_laplace(clean_gray, sigma=2.0)) * 4.0
    log_s2 = np.abs(ndimage.gaussian_laplace(clean_gray, sigma=4.0)) * 16.0
    resp = np.maximum(log_s1, log_s2)
    resp = np.where(valid, resp, 0.0)

    r_max = float(resp.max())
    if r_max <= 1e-6:
        return {
            "count": 0,
            "density_per_10k_px": 0.0,
            "mean_circularity": 0.0,
            "mean_radius_px": 0.0,
            "note": "Candidate circular/crater-like features only; not independently validated impact craters.",
        }

    resp_u8 = np.clip(resp / r_max * 255.0, 0.0, 255.0)
    t_otsu = max(40, dip.otsu_threshold(resp_u8))
    binary = resp_u8 >= t_otsu
    binary = ndimage.binary_opening(binary, structure=np.ones((3, 3), dtype=bool))

    labeled, num = ndimage.label(binary)
    if num == 0:
        return {
            "count": 0,
            "density_per_10k_px": 0.0,
            "mean_circularity": 0.0,
            "mean_radius_px": 0.0,
            "note": "Candidate circular/crater-like features only; not independently validated impact craters.",
        }

    # Measure area and boundary perimeter for each connected component
    slices = ndimage.find_objects(labeled)
    circularities: list[float] = []
    radii: list[float] = []
    min_area = 12
    max_area = max(400, int(0.08 * valid.sum()))

    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub = labeled[slc] == idx
        area = int(sub.sum())
        if area < min_area or area > max_area:
            continue
        # Perimeter proxy: pixels in component with at least one background 4-neighbor
        eroded = ndimage.binary_erosion(sub)
        perimeter = int((sub & ~eroded).sum())
        if perimeter <= 0:
            continue
        # Isoperimetric quotient (capped at 1.0 for discrete pixel grids)
        circ = min(1.0, (4.0 * math.pi * area) / (perimeter * perimeter))
        if circ >= 0.55:
            circularities.append(circ)
            radii.append(math.sqrt(area / math.pi))

    valid_px = max(1, int(valid.sum()))
    count = len(circularities)
    return {
        "count": count,
        "density_per_10k_px": round(count / valid_px * 10000.0, 4),
        "mean_circularity": round(float(np.mean(circularities)), 4) if circularities else 0.0,
        "mean_radius_px": round(float(np.mean(radii)), 3) if radii else 0.0,
        "note": "Candidate circular/crater-like features only; not independently validated impact craters.",
    }
