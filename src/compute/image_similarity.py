"""Feature-based Image Processing Similarity Engine (Engine Two).

Compares numerical feature vectors extracted from a planetary reference image
(Moon/Mars) and an Earth candidate image across five orthogonal feature groups:

  1. Texture similarity      (GLCM + multi-scale LBP + local variance)
  2. Edge similarity         (Canny edge density + Sobel gradient scale)
  3. Morphology similarity   (RMS roughness + gradient hist + granulometry +
                              candidate circular-feature density)
  4. Frequency similarity    (2D FFT radial energy profile + low/high energy +
                              spectral entropy)
  5. Histogram similarity    (32-bin intensity distribution + entropy + contrast)

Each component similarity S_j is normalized to [0, 1], and the overall image
similarity is computed via a documented, configurable weighted average:

    S_i = sum_j (w_j * S_j) / sum_j w_j,   S_i in [0, 1]

Raw pixel-level metrics (MSE, PSNR, SSIM) are NOT used as the primary cross-planet
similarity metric because orbital planetary mosaics and terrestrial imagery are
not spatially co-registered pixel-for-pixel; they may be returned strictly as
labeled supplementary metrics with ``spatial_alignment_valid = False``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from src.compute import dip

FEATURE_GROUPS: tuple[str, ...] = (
    "texture",
    "edge",
    "morphology",
    "frequency",
    "histogram",
)

# Balanced default feature weights (configurable via API / UI)
DEFAULT_IMAGE_WEIGHTS: dict[str, float] = {
    "texture": 0.25,
    "edge": 0.20,
    "morphology": 0.25,
    "frequency": 0.20,
    "histogram": 0.10,
}


class ImageSimilarityError(ValueError):
    """Raised on invalid image similarity weights or malformed feature vectors."""


def _bhattacharyya(h1: list[float], h2: list[float]) -> float:
    """Bhattacharyya coefficient in [0, 1] between two normalized histograms."""
    a = np.asarray(h1, dtype=np.float64)
    b = np.asarray(h2, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    sa, sb = float(a.sum()), float(b.sum())
    if sa <= 1e-12 and sb <= 1e-12:
        return 1.0
    if sa <= 1e-12 or sb <= 1e-12:
        return 0.0
    an = np.maximum(a / sa, 0.0)
    bn = np.maximum(b / sb, 0.0)
    return float(np.clip(np.sum(np.sqrt(an * bn)), 0.0, 1.0))


def _scalar_sim(v1: float, v2: float, scale: float) -> float:
    """Bounded similarity in [0, 1] via exp(-|v1 - v2| / scale)."""
    if not (math.isfinite(v1) and math.isfinite(v2)):
        return 0.0
    s = max(1e-9, float(scale))
    return float(math.exp(-abs(float(v1) - float(v2)) / s))


def validate_image_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    """Validate and merge user-supplied feature-group weights."""
    merged = dict(DEFAULT_IMAGE_WEIGHTS)
    if weights:
        unknown = set(weights) - set(FEATURE_GROUPS)
        if unknown:
            raise ImageSimilarityError(f"unknown image feature weights: {sorted(unknown)}")
        for k, v in weights.items():
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                raise ImageSimilarityError(f"weight for {k!r} must be finite and >= 0, got {v}")
            merged[k] = fv
    if sum(merged.values()) <= 0.0:
        raise ImageSimilarityError("at least one image feature weight must be > 0")
    return merged


def compute_image_similarity(
    ref_features: Mapping[str, Any],
    cand_features: Mapping[str, Any],
    weights: Mapping[str, float] | None = None,
    ref_rgb: np.ndarray | None = None,
    cand_rgb: np.ndarray | None = None,
    spatial_alignment_valid: bool = False,
) -> dict[str, Any]:
    """Compare two extracted feature dicts and return normalized S_i in [0, 1]."""
    w = validate_image_weights(weights)

    # 1. Texture similarity (GLCM + multi-scale LBP + multi-scale local std)
    rt, ct = ref_features["texture"], cand_features["texture"]
    glcm_sim = float(
        np.mean(
            [
                _scalar_sim(rt["glcm"]["contrast"], ct["glcm"]["contrast"], 0.15),
                _scalar_sim(rt["glcm"]["homogeneity"], ct["glcm"]["homogeneity"], 0.25),
                _scalar_sim(rt["glcm"]["energy"], ct["glcm"]["energy"], 0.25),
                _scalar_sim(rt["glcm"]["correlation"], ct["glcm"]["correlation"], 0.40),
            ]
        )
    )
    lbp_sim = 0.5 * (
        _bhattacharyya(rt["lbp"]["hist_r1"], ct["lbp"]["hist_r1"])
        + _bhattacharyya(rt["lbp"]["hist_r2"], ct["lbp"]["hist_r2"])
    )
    ms_sim = float(
        np.mean(
            [
                _scalar_sim(rt["multiscale"][k], ct["multiscale"][k], 0.12)
                for k in rt["multiscale"]
                if k in ct["multiscale"]
            ]
        )
    )
    s_texture = float(np.clip(0.40 * glcm_sim + 0.40 * lbp_sim + 0.20 * ms_sim, 0.0, 1.0))

    # 2. Edge similarity (Canny edge density + Sobel gradient scale)
    re, ce = ref_features["edge"], cand_features["edge"]
    s_edge = float(
        np.clip(
            0.50 * _scalar_sim(re["canny_edge_density"], ce["canny_edge_density"], 0.10)
            + 0.30 * _scalar_sim(re["sobel_mean"], ce["sobel_mean"], 0.08)
            + 0.20 * _scalar_sim(re["sobel_p90"], ce["sobel_p90"], 0.18),
            0.0,
            1.0,
        )
    )

    # 3. Morphology similarity (RMS roughness + gradient distribution + granulometry + circular density)
    rm, cm = ref_features["morphology"], cand_features["morphology"]
    rough_sim = 0.5 * (
        _scalar_sim(rm["roughness_rms_w5"], cm["roughness_rms_w5"], 0.10)
        + _scalar_sim(rm["roughness_rms_w11"], cm["roughness_rms_w11"], 0.12)
    )
    grad_dist_sim = _bhattacharyya(rm["gradient_hist"], cm["gradient_hist"])
    gran_sim = 0.5 * (
        _scalar_sim(rm["morph_open_ratio"], cm["morph_open_ratio"], 0.08)
        + _scalar_sim(rm["morph_close_ratio"], cm["morph_close_ratio"], 0.08)
    )
    circ_sim = _scalar_sim(
        rm["candidate_circular_features"]["density_per_10k_px"],
        cm["candidate_circular_features"]["density_per_10k_px"],
        4.0,
    )
    s_morphology = float(
        np.clip(
            0.30 * rough_sim + 0.30 * grad_dist_sim + 0.25 * gran_sim + 0.15 * circ_sim,
            0.0,
            1.0,
        )
    )

    # 4. Frequency-domain similarity (radial 2D FFT profile + low/high energy + spectral entropy)
    rf, cf = ref_features["frequency"], cand_features["frequency"]
    radial_sim = _bhattacharyya(rf["radial_profile"], cf["radial_profile"])
    band_sim = 0.5 * (
        _scalar_sim(rf["low_freq_energy"], cf["low_freq_energy"], 0.25)
        + _scalar_sim(rf["high_freq_energy"], cf["high_freq_energy"], 0.20)
    )
    spec_ent_sim = _scalar_sim(rf["spectral_entropy"], cf["spectral_entropy"], 0.30)
    s_frequency = float(np.clip(0.55 * radial_sim + 0.30 * band_sim + 0.15 * spec_ent_sim, 0.0, 1.0))

    # 5. Histogram similarity (32-bin intensity distribution + entropy + RMS contrast)
    rh, ch = ref_features["histogram"], cand_features["histogram"]
    hist_sim = _bhattacharyya(rh["bins_32"], ch["bins_32"])
    ent_sim = _scalar_sim(rh["entropy_bits"], ch["entropy_bits"], 2.0)
    con_sim = _scalar_sim(rh["rms_contrast"], ch["rms_contrast"], 0.15)
    s_histogram = float(np.clip(0.55 * hist_sim + 0.25 * ent_sim + 0.20 * con_sim, 0.0, 1.0))

    components = {
        "texture": round(s_texture, 6),
        "edge": round(s_edge, 6),
        "morphology": round(s_morphology, 6),
        "frequency": round(s_frequency, 6),
        "histogram": round(s_histogram, 6),
    }

    w_sum = sum(w[k] for k in FEATURE_GROUPS)
    s_image = sum(w[k] * components[k] for k in FEATURE_GROUPS) / w_sum
    s_image = round(float(np.clip(s_image, 0.0, 1.0)), 6)

    supplementary: dict[str, Any] = {
        "spatial_alignment_valid": bool(spatial_alignment_valid),
        "note": (
            "Pixel-wise metrics (MSE/PSNR/SSIM) are supplementary only; cross-planet "
            "scenes are not spatially co-registered pixel-for-pixel, so primary S_i "
            "uses rotation- and shift-tolerant feature vectors."
        ),
    }
    if ref_rgb is not None and cand_rgb is not None and ref_rgb.shape[:2] == cand_rgb.shape[:2]:
        supplementary["pixel_metrics"] = dip.quality_metrics(
            dip.to_grayscale(ref_rgb),
            dip.to_grayscale(cand_rgb),
        )

    return {
        "image_similarity": s_image,
        "components": components,
        "weights": {k: round(w[k] / w_sum, 6) for k in FEATURE_GROUPS},
        "raw_weights": {k: round(w[k], 6) for k in FEATURE_GROUPS},
        "supplementary": supplementary,
    }
