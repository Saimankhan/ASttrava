"""Tests for the deterministic Digital Image Processing (DIP) engine and API."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import app
from src.compute import dip


def _synthetic_scene() -> np.ndarray:
    """64x64 synthetic RGB image with a bright plateau, gradient ramp, and dark crater."""
    yy, xx = np.mgrid[0:64, 0:64]
    base = np.clip((xx * 3.0 + yy * 1.2), 20, 220)
    # Bright square plateau
    base[12:30, 12:30] = 230.0
    # Dark circular crater
    crater = (xx - 46) ** 2 + (yy - 44) ** 2 <= 9**2
    base[crater] = 25.0
    r = np.clip(base, 0, 255).astype(np.uint8)
    g = np.clip(base * 0.9 + 10, 0, 255).astype(np.uint8)
    b = np.clip(base * 0.75 + 20, 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


@pytest.mark.parametrize("op_id", list(dip.OPERATIONS.keys()))
def test_every_dip_operation_succeeds_deterministically(op_id: str) -> None:
    scene = _synthetic_scene()
    res = dip.apply_operation(scene, op_id)

    assert res["operation"] == op_id
    assert res["width"] == 64
    assert res["height"] == 64
    assert len(res["histograms"]["original"]) == 256
    assert len(res["histograms"]["processed"]) == 256
    assert sum(res["histograms"]["original"]) == 64 * 64
    assert sum(res["histograms"]["processed"]) == 64 * 64

    # Both PNG outputs must decode cleanly
    for field in ("original_png_b64", "processed_png_b64"):
        raw = base64.b64decode(res[field])
        with Image.open(io.BytesIO(raw)) as im:
            assert im.size == (64, 64)

    if res["category"] == "frequency":
        assert res["spectrum_png_b64"] is not None

    comp = res["metrics"]["comparison"]
    assert -1.0 <= comp["ssim"] <= 1.0
    assert comp["mse"] >= 0.0


def test_otsu_separates_bimodal_image() -> None:
    bimodal = np.full((64, 64), 40.0)
    bimodal[:, 32:] = 210.0
    t_opt = dip.otsu_threshold(bimodal)
    assert 40 <= t_opt <= 210


def test_canny_detects_square_edges() -> None:
    img = np.zeros((64, 64), dtype=np.float64)
    img[16:48, 16:48] = 255.0
    edges = dip.canny_edges(img, sigma=1.0, low_ratio=0.1, high_ratio=0.25)
    assert edges.dtype == np.uint8
    assert (edges > 0).any()
    # Center of flat square should not be an edge
    assert edges[32, 32] == 0


def test_ssim_identical_is_one() -> None:
    gray = dip.to_grayscale(_synthetic_scene())
    assert dip.compute_ssim(gray, gray) == pytest.approx(1.0, abs=1e-6)


def test_hazard_segmentation_percentages_sum_to_100() -> None:
    res = dip.apply_operation(_synthetic_scene(), "hazard_segmentation", {"hazard_threshold": 30, "kernel_size": 3})
    extra = res["metrics"]["extra"]
    assert extra["safe_area_pct"] + extra["hazard_area_pct"] == pytest.approx(100.0, abs=0.05)


def test_dip_api_endpoints_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OFFLINE", "1")
    client = TestClient(app)

    ops_resp = client.get("/api/dip/operations")
    assert ops_resp.status_code == 200
    ops_data = ops_resp.json()
    assert len(ops_data["categories"]) == 6
    assert len(ops_data["operations"]) == len(dip.OPERATIONS)

    src_resp = client.get("/api/dip/sources")
    assert src_resp.status_code == 200
    sources = src_resp.json()["sources"]
    assert len(sources) > 0
    for s in sources:
        assert s["dataset_id"]
        assert s["source_url"]

    # Run on first offline source
    proc_resp = client.post(
        "/api/dip/process",
        json={"source_id": sources[0]["id"], "operation": "sobel", "params": {}},
    )
    assert proc_resp.status_code == 200
    body = proc_resp.json()
    assert body["operation"] == "sobel"
    assert body["source"]["dataset_id"] == sources[0]["dataset_id"]
    assert body["metrics"]["original"]["entropy_bits"] >= 0.0

    # Run on global NASA predictor raster
    pred_resp = client.post(
        "/api/dip/process",
        json={"source_id": "predictor:elevation", "operation": "false_color_thermal", "params": {}},
    )
    assert pred_resp.status_code == 200
    assert pred_resp.json()["source"]["id"] == "predictor:elevation"

    # Run on uploaded base64 PNG
    buf = io.BytesIO()
    Image.fromarray(_synthetic_scene()).save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    up_resp = client.post(
        "/api/dip/process",
        json={"image_b64": b64, "operation": "butterworth_lpf", "params": {"cutoff": 15, "order": 2}},
    )
    assert up_resp.status_code == 200
    assert up_resp.json()["source"]["dataset_id"] == "user_upload"
    assert up_resp.json()["spectrum_png_b64"] is not None

    # Invalid operation -> 422
    bad_resp = client.post("/api/dip/process", json={"operation": "does_not_exist"})
    assert bad_resp.status_code == 422
