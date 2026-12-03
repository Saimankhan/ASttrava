"""Deterministic texture analysis for planetary and terrestrial surface imagery.

Pure NumPy + SciPy implementations of:
- Gray-Level Co-occurrence Matrix (GLCM) descriptors across 4 orientations
  (0, 45, 90, 135 deg) and multiple spatial scales: contrast, homogeneity,
  energy (ASM^0.5), and correlation.
- Local Binary Patterns (LBP) at two radii (R=1, R=2) using 8 circular
  neighbors, yielding rotation-aware uniformity and normalized histogram
  descriptors plus an LBP visualization image.
- Multi-scale local variance texture distribution (3x3, 7x7, 15x15 windows).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

GLCM_LEVELS = 32
GLCM_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 1),   # 0 deg (E)
    (-1, 1),  # 45 deg (NE)
    (-1, 0),  # 90 deg (N)
    (-1, -1), # 135 deg (NW)
)


def _quantize(gray: np.ndarray, levels: int = GLCM_LEVELS) -> np.ndarray:
    """Quantize [0, 255] grayscale array into integer bins [0, levels - 1]."""
    clipped = np.clip(np.nan_to_num(gray, nan=0.0), 0.0, 255.0)
    return np.minimum((clipped / 256.0 * levels).astype(np.int32), levels - 1)


def compute_glcm_features(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    distances: tuple[int, ...] = (1, 3),
    levels: int = GLCM_LEVELS,
) -> dict[str, float]:
    """Compute symmetric, rotation-averaged GLCM descriptors across scales."""
    h, w = gray.shape
    if h < 4 or w < 4:
        return {
            "contrast": 0.0,
            "homogeneity": 1.0,
            "energy": 1.0,
            "correlation": 1.0,
        }

    q = _quantize(gray, levels=levels)
    valid = np.isfinite(gray) if mask is None else (np.isfinite(gray) & mask.astype(bool))

    ii, jj = np.indices((levels, levels), dtype=np.float64)
    diff_sq = (ii - jj) ** 2
    abs_diff = np.abs(ii - jj)

    contrasts: list[float] = []
    homogeneities: list[float] = []
    energies: list[float] = []
    correlations: list[float] = []

    for d in distances:
        if d >= min(h, w):
            continue
        for dy, dx in GLCM_OFFSETS:
            r0 = max(0, -dy * d)
            r1 = min(h, h - dy * d)
            c0 = max(0, -dx * d)
            c1 = min(w, w - dx * d)
            if r1 <= r0 or c1 <= c0:
                continue

            src = q[r0:r1, c0:c1]
            dst = q[r0 + dy * d : r1 + dy * d, c0 + dx * d : c1 + dx * d]
            pair_valid = valid[r0:r1, c0:c1] & valid[r0 + dy * d : r1 + dy * d, c0 + dx * d : c1 + dx * d]
            if not np.any(pair_valid):
                continue

            s_v = src[pair_valid]
            d_v = dst[pair_valid]
            flat = s_v * levels + d_v
            mat = np.bincount(flat, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
            # Symmetrize so 0 deg == 180 deg, etc.
            mat = mat + mat.T
            total = mat.sum()
            if total <= 0:
                continue
            p = mat / total

            contrast = float(np.sum(p * diff_sq)) / ((levels - 1) ** 2)
            homogeneity = float(np.sum(p / (1.0 + abs_diff)))
            asm = float(np.sum(p * p))
            energy = math.sqrt(max(0.0, asm))

            mu_i = float(np.sum(ii * p))
            mu_j = float(np.sum(jj * p))
            sig_i = math.sqrt(max(0.0, float(np.sum(((ii - mu_i) ** 2) * p))))
            sig_j = math.sqrt(max(0.0, float(np.sum(((jj - mu_j) ** 2) * p))))
            if sig_i > 1e-12 and sig_j > 1e-12:
                corr = float(np.sum(((ii - mu_i) * (jj - mu_j)) * p)) / (sig_i * sig_j)
                corr = max(-1.0, min(1.0, corr))
            else:
                # Constant texture patch has zero variance; treat self-correlation as 1.0
                corr = 1.0

            contrasts.append(contrast)
            homogeneities.append(homogeneity)
            energies.append(energy)
            correlations.append(corr)

    if not contrasts:
        return {"contrast": 0.0, "homogeneity": 1.0, "energy": 1.0, "correlation": 1.0}

    return {
        "contrast": round(float(np.mean(contrasts)), 6),
        "homogeneity": round(float(np.mean(homogeneities)), 6),
        "energy": round(float(np.mean(energies)), 6),
        "correlation": round(float(np.mean(correlations)), 6),
    }


def compute_lbp_map(gray: np.ndarray, radius: int = 1) -> np.ndarray:
    """Compute 8-neighbor Local Binary Pattern code image (uint8 in [0, 255])."""
    h, w = gray.shape
    r = max(1, int(radius))
    if h <= 2 * r or w <= 2 * r:
        return np.zeros((h, w), dtype=np.uint8)

    g = np.nan_to_num(gray.astype(np.float64), nan=0.0)
    padded = np.pad(g, r, mode="edge")
    center = g
    # 8 clockwise offsets at distance r
    offsets = (
        (-r, -r), (-r, 0), (-r, r), (0, r),
        (r, r), (r, 0), (r, -r), (0, -r),
    )
    code = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        nbr = padded[r + dy : r + dy + h, r + dx : r + dx + w]
        code |= ((nbr >= center).astype(np.uint8) << bit)
    return code


def compute_lbp_features(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    bins: int = 16,
) -> dict[str, Any]:
    """Compute multi-scale LBP (R=1 and R=2) normalized histogram and entropy."""
    valid = np.isfinite(gray) if mask is None else (np.isfinite(gray) & mask.astype(bool))
    lbp_r1 = compute_lbp_map(gray, radius=1)
    lbp_r2 = compute_lbp_map(gray, radius=2)

    if not np.any(valid):
        zero_hist = [0.0] * bins
        return {
            "hist_r1": zero_hist,
            "hist_r2": zero_hist,
            "entropy_r1": 0.0,
            "entropy_r2": 0.0,
        }

    def _binned_hist(lbp: np.ndarray) -> tuple[list[float], float]:
        vals = lbp[valid]
        counts, _ = np.histogram(vals, bins=bins, range=(0, 256))
        total = float(counts.sum())
        if total <= 0:
            return [0.0] * bins, 0.0
        probs = counts.astype(np.float64) / total
        nz = probs[probs > 0]
        ent = float(-np.sum(nz * np.log2(nz)))
        return [round(float(p), 6) for p in probs], round(ent, 4)

    h1, e1 = _binned_hist(lbp_r1)
    h2, e2 = _binned_hist(lbp_r2)
    return {
        "hist_r1": h1,
        "hist_r2": h2,
        "entropy_r1": e1,
        "entropy_r2": e2,
    }


def compute_multiscale_variance(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    windows: tuple[int, ...] = (3, 7, 15),
) -> dict[str, float]:
    """Mean normalized local standard deviation across multiple spatial windows."""
    valid = np.isfinite(gray) if mask is None else (np.isfinite(gray) & mask.astype(bool))
    if not np.any(valid):
        return {f"std_w{w}": 0.0 for w in windows}

    fill = float(np.mean(gray[valid]))
    clean = np.where(valid, gray.astype(np.float64), fill)
    out: dict[str, float] = {}
    for w in windows:
        mean = ndimage.uniform_filter(clean, size=w, mode="nearest")
        sq_mean = ndimage.uniform_filter(clean * clean, size=w, mode="nearest")
        local_std = np.sqrt(np.maximum(sq_mean - mean * mean, 0.0))
        out[f"std_w{w}"] = round(float(np.mean(local_std[valid])) / 255.0, 6)
    return out


def analyze_texture(gray: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Run the full deterministic texture analysis suite."""
    glcm = compute_glcm_features(gray, mask=mask)
    lbp = compute_lbp_features(gray, mask=mask)
    multiscale = compute_multiscale_variance(gray, mask=mask)
    return {
        "glcm": glcm,
        "lbp": lbp,
        "multiscale": multiscale,
    }
