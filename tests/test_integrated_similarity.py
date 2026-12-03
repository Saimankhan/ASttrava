"""Automated tests for the Integrated Environmental & Image Processing Similarity Engine."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.compute import (
    feature_fusion,
    frequency_analysis,
    image_features,
    image_similarity,
    morphology_analysis,
    texture_analysis,
)


def _synthetic_terrain(seed: int = 42, size: int = 96) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    base = 110.0 + 40.0 * np.sin(xx / 9.0) * np.cos(yy / 11.0) + rng.normal(0.0, 12.0, (size, size))
    # Add two circular crater-like depressions
    for cy, cx, rad in ((28, 32, 8), (64, 62, 10)):
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        base[d2 <= rad * rad] -= 55.0
    g = np.clip(base, 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


# ---------------------------------------------------------------------------
# Edge cases: empty, too small, constant, NaN, mismatched dimensions
# ---------------------------------------------------------------------------


def test_empty_and_small_images_raise_clean_error() -> None:
    with pytest.raises(image_features.ImageFeatureError):
        image_features.extract_image_features(np.array([]))
    with pytest.raises(image_features.ImageFeatureError):
        image_features.extract_image_features(np.zeros((4, 4, 3), dtype=np.uint8))


def test_all_nan_image_raises_clean_error() -> None:
    nan_img = np.full((32, 32, 3), np.nan, dtype=np.float64)
    with pytest.raises(image_features.ImageFeatureError):
        image_features.extract_image_features(nan_img)


def test_partial_nan_and_constant_images_are_handled_deterministically() -> None:
    # Partial NaN image
    img = _synthetic_terrain(1, 64).astype(np.float64)
    img[:10, :10, :] = np.nan
    feats = image_features.extract_image_features(img)
    assert feats["preprocessing"]["nodata_fraction"] > 0.0
    assert 0.0 <= feats["texture"]["glcm"]["homogeneity"] <= 1.0

    # Constant-value image
    const = np.full((64, 64, 3), 128, dtype=np.uint8)
    c_feats = image_features.extract_image_features(const)
    assert c_feats["texture"]["glcm"]["contrast"] == 0.0
    assert c_feats["texture"]["glcm"]["homogeneity"] == 1.0
    assert c_feats["frequency"]["low_freq_energy"] == 0.0
    assert c_feats["morphology"]["candidate_circular_features"]["count"] == 0


def test_different_dimensions_normalize_and_compare_cleanly() -> None:
    a = _synthetic_terrain(7, 80)
    b = _synthetic_terrain(7, 144)
    fa = image_features.extract_image_features(a)
    fb = image_features.extract_image_features(b)
    sim = image_similarity.compute_image_similarity(fa, fb)
    assert 0.0 <= sim["image_similarity"] <= 1.0
    for val in sim["components"].values():
        assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# Feature extraction & similarity math
# ---------------------------------------------------------------------------


def test_self_similarity_is_one() -> None:
    img = _synthetic_terrain(10, 96)
    f = image_features.extract_image_features(img)
    sim = image_similarity.compute_image_similarity(f, f)
    assert sim["image_similarity"] == pytest.approx(1.0, abs=1e-6)
    for val in sim["components"].values():
        assert val == pytest.approx(1.0, abs=1e-6)


def test_texture_morphology_frequency_modules_individually() -> None:
    gray = _synthetic_terrain(3, 96)[..., 0].astype(np.float64)
    tex = texture_analysis.analyze_texture(gray)
    assert set(tex["glcm"].keys()) == {"contrast", "homogeneity", "energy", "correlation"}
    assert len(tex["lbp"]["hist_r1"]) == 16

    morph = morphology_analysis.analyze_morphology(gray)
    assert len(morph["gradient_hist"]) == 16
    assert "candidate_circular_features" in morph

    freq = frequency_analysis.analyze_frequency(gray)
    assert len(freq["radial_profile"]) == 16
    assert 0.0 <= freq["spectral_entropy"] <= 1.0


def test_invalid_image_weights_rejected() -> None:
    f = image_features.extract_image_features(_synthetic_terrain(2, 64))
    with pytest.raises(image_similarity.ImageSimilarityError):
        image_similarity.compute_image_similarity(f, f, weights={"unknown": 1.0})
    with pytest.raises(image_similarity.ImageSimilarityError):
        image_similarity.compute_image_similarity(f, f, weights={"texture": -0.5})
    with pytest.raises(image_similarity.ImageSimilarityError):
        image_similarity.compute_image_similarity(
            f, f, weights={g: 0.0 for g in image_similarity.FEATURE_GROUPS}
        )


# ---------------------------------------------------------------------------
# Engine Three: Fusion, weight validation, and missing-modality policy
# ---------------------------------------------------------------------------


def test_fusion_modes_and_weight_validation() -> None:
    res = feature_fusion.fuse_scores(0.80, 0.50, "integrated", alpha=0.60, beta=0.40)
    assert res["integrated_score"] == pytest.approx(0.68, abs=1e-6)
    assert res["environmental_contribution"] == pytest.approx(0.48, abs=1e-6)
    assert res["image_contribution"] == pytest.approx(0.20, abs=1e-6)
    assert res["available"] is True

    env_only = feature_fusion.fuse_scores(0.80, 0.50, "environmental")
    assert env_only["alpha"] == 1.0 and env_only["beta"] == 0.0
    assert env_only["integrated_score"] == pytest.approx(0.80, abs=1e-6)

    img_only = feature_fusion.fuse_scores(0.80, 0.50, "image")
    assert img_only["alpha"] == 0.0 and img_only["beta"] == 1.0
    assert img_only["integrated_score"] == pytest.approx(0.50, abs=1e-6)

    # alpha + beta != 1 must raise FusionError
    with pytest.raises(feature_fusion.FusionError):
        feature_fusion.resolve_weights("integrated", alpha=0.7, beta=0.5)
    with pytest.raises(feature_fusion.FusionError):
        feature_fusion.resolve_weights("integrated", alpha=-0.1, beta=1.1)


def test_missing_image_never_silently_becomes_zero() -> None:
    # Default policy: unavailable
    unavail = feature_fusion.fuse_scores(0.85, None, "integrated", alpha=0.60, beta=0.40)
    assert unavail["available"] is False
    assert unavail["integrated_score"] is None
    assert unavail["image_score"] is None

    # Explicit fallback policy
    fb = feature_fusion.fuse_scores(
        0.85, None, "integrated", alpha=0.60, beta=0.40, missing_modality="fallback_environmental"
    )
    assert fb["available"] is True
    assert fb["fallback_applied"] is True
    assert fb["integrated_score"] == pytest.approx(0.85, abs=1e-6)


# ---------------------------------------------------------------------------
# End-to-end Offline API Tests & Backward Compatibility
# ---------------------------------------------------------------------------


def test_api_score_backward_compatibility_and_integrated_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OFFLINE", "1")
    client = TestClient(app)

    # 1. Existing default call (environmental-only) remains untouched
    r_env = client.post("/api/score", json={"target_id": "lunar_south_pole", "top_k": 5})
    assert r_env.status_code == 200
    d_env = r_env.json()
    assert d_env["scoring_mode"] == "environmental"
    assert len(d_env["results"]) == 5

    # 2. Integrated mode (alpha=0.60, beta=0.40)
    r_int = client.post(
        "/api/score",
        json={
            "target_id": "jezero_crater",
            "top_k": 5,
            "scoring_mode": "integrated",
            "alpha": 0.6,
            "beta": 0.4,
            "image_tier": "auto",
        },
    )
    assert r_int.status_code == 200
    d_int = r_int.json()
    assert d_int["scoring_mode"] == "integrated"
    assert d_int["fusion_weights"] == {"alpha": 0.6, "beta": 0.4}
    assert d_int["image_coverage"]["total_land_cells"] == 78247
    assert len(d_int["results"]) > 0
    first = d_int["results"][0]
    assert first["environmental_score"] is not None
    assert first["image_score"] is not None
    assert first["integrated_score"] == pytest.approx(
        0.6 * first["environmental_score"] + 0.4 * first["image_score"], abs=1e-4
    )

    # 3. Invalid alpha+beta -> 422
    r_bad = client.post(
        "/api/score",
        json={"target_id": "jezero_crater", "scoring_mode": "integrated", "alpha": 0.8, "beta": 0.8},
    )
    assert r_bad.status_code == 422


def test_planetary_compare_similarity_features_and_evaluate_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OFFLINE", "1")
    client = TestClient(app)

    # /api/image/features
    f_resp = client.post("/api/image/features", json={"target_id": "lunar_south_pole"})
    assert f_resp.status_code == 200
    assert f_resp.json()["metadata"]["dataset_id"] == "nasa_lro_wac_global_mosaic"

    # /api/image/similarity
    s_resp = client.post(
        "/api/image/similarity",
        json={"target_id": "lunar_south_pole", "lat": 34.75, "lon": 79.75, "image_tier": "auto"},
    )
    assert s_resp.status_code == 200
    s_data = s_resp.json()
    assert s_data["available"] is True
    assert 0.0 <= s_data["image_similarity"] <= 1.0

    # /api/planetary/compare (full side-by-side)
    c_resp = client.post(
        "/api/planetary/compare",
        json={
            "target_id": "jezero_crater",
            "lat": 34.75,
            "lon": 79.75,
            "operation": "sobel",
            "scoring_mode": "integrated",
            "alpha": 0.6,
            "beta": 0.4,
        },
    )
    assert c_resp.status_code == 200
    c_data = c_resp.json()
    assert c_data["planetary_panel"]["original_png_b64"]
    assert c_data["planetary_panel"]["processed_png_b64"]
    assert c_data["earth_panel"]["available"] is True
    assert c_data["earth_panel"]["original_png_b64"]
    assert c_data["earth_panel"]["processed_png_b64"]
    assert c_data["difference_map"]["spatial_alignment_valid"] is False

    # Missing high-res image policy check (middle of Sahara cell without cached z10 tiles)
    m_resp = client.post(
        "/api/planetary/compare",
        json={
            "target_id": "jezero_crater",
            "lat": 15.25,
            "lon": 10.25,
            "image_tier": "high_res_only",
            "missing_modality": "unavailable",
        },
    )
    assert m_resp.status_code == 200
    m_data = m_resp.json()
    assert m_data["earth_panel"]["available"] is False
    assert m_data["fusion"]["available"] is False
    assert m_data["fusion"]["integrated_score"] is None

    # /api/planetary/evaluate
    e_resp = client.post(
        "/api/planetary/evaluate",
        json={"target_id": "lunar_south_pole", "alpha": 0.6, "beta": 0.4},
    )
    assert e_resp.status_code == 200
    e_data = e_resp.json()
    assert "environmental_only" in e_data["models"]
    assert "image_only" in e_data["models"]
    assert "integrated" in e_data["models"]
    assert e_data["models"]["integrated"]["n_neg"] > 0
    assert e_data["models"]["integrated"]["roc_auc"] is not None
    assert len(e_data["weight_sensitivity"]) == 6

    # Static frontend page
    p_resp = client.get("/planetary-analyzer.html")
    assert p_resp.status_code == 200
    assert "Planetary &amp; Earth Analyzer" in p_resp.text
