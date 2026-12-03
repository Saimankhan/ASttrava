"""Unified planetary & terrestrial image loading, preprocessing, and feature extraction.

Offline-first design:
- Planetary reference patches are cropped from Astrava's committed global
  equirectangular mosaics (LRO WAC Moon 4096x2048, Viking MDIM 2.1 Mars 4096x2048).
- Earth candidate patches use verified offline cached imagery with explicit tier
  and sensor provenance:
    Tier 1 ("sentinel2_z10"):   Cached 4x4 Sentinel-2 Cloudless 2020 mosaics (~150 m/px)
    Tier 2 ("bluemarble_thumb"): Cached 320x320 NASA Blue Marble thumbnails
    Tier 3 ("bluemarble_hd"):   Committed 8192x4096 NASA Blue Marble HD global mosaic (~4.9 km/px)
  When ``image_tier == "high_res_only"``, only Tier 1 cells are eligible; other
  cells explicitly return ``None`` (missing modality) rather than silently
  substituting lower-resolution imagery.

Reuses ``src/compute/dip.py`` for preprocessing and edge extraction, and caches
extracted feature vectors keyed by
``(dataset_id, source_key, preprocess_op, params_hash, FEATURE_VERSION)``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from src.acquire import sitetiles
from src.acquire.download import REPO_ROOT
from src.compute import dip, frequency_analysis, morphology_analysis, terrain, texture_analysis

FEATURE_VERSION = "1.0.0"
PATCH_SIZE = 256  # normalized square patch size for comparable feature extraction
MAX_FEATURE_CACHE = 4096

WEB_ASSETS = REPO_ROOT / "web" / "assets"
THUMBS_DIR = REPO_ROOT / "cache" / "thumbs"

PLANETARY_META: dict[str, dict[str, str]] = {
    "moon": {
        "file": "moon.jpg",
        "dataset_id": "nasa_lro_wac_global_mosaic",
        "source_url": "https://trek.nasa.gov/moon/",
        "sensor": "LRO Wide Angle Camera (WAC) Global Mosaic",
        "acquisition_date": "2009-2013 composite",
        "resolution_note": "Global equirectangular 4096x2048 (~2.66 km/px at equator)",
    },
    "mars": {
        "file": "mars.jpg",
        "dataset_id": "nasa_viking_mdim21_global_mosaic",
        "source_url": "https://trek.nasa.gov/mars/",
        "sensor": "Viking Orbiter MDIM 2.1 Color Mosaic",
        "acquisition_date": "1976-1980 composite",
        "resolution_note": "Global equirectangular 4096x2048 (~5.20 km/px at equator)",
    },
}

EARTH_HD_META: dict[str, str] = {
    "file": "earth_hd.jpg",
    "dataset_id": "nasa_gibs_blue_marble_hd",
    "source_url": "https://nasa-gibs.github.io/gibs-api-docs/available-visualizations/",
    "sensor": "MODIS Blue Marble Shaded Relief & Bathymetry",
    "acquisition_date": "2004 composite",
    "resolution_note": "Global equirectangular 8192x4096 (~4.89 km/px at equator)",
}


class ImageFeatureError(ValueError):
    """Raised when an image is empty, invalid, or cannot be processed."""


@lru_cache(maxsize=4)
def _load_basemap_array(path_str: str) -> np.ndarray:
    """Load and cache a global equirectangular RGB basemap in memory."""
    p = Path(path_str)
    if not p.exists():
        raise ImageFeatureError(f"basemap asset not found: {p}")
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def _crop_equirectangular_patch(
    mosaic: np.ndarray,
    lat: float,
    lon: float,
    window_deg: float = 12.0,
    out_size: int = PATCH_SIZE,
) -> np.ndarray:
    """Crop a square patch centered on (lat, lon) with longitude wrap & polar clamp."""
    h, w, _ = mosaic.shape
    half_h = max(8, round((window_deg / 180.0) * h / 2.0))
    half_w = max(8, round((window_deg / 360.0) * w / 2.0))

    cy = round((90.0 - float(lat)) / 180.0 * (h - 1))
    cx = round(((float(lon) + 180.0) % 360.0) / 360.0 * (w - 1))

    # Clamp latitude row window so polar targets (-90 deg) return a valid polar strip
    y0 = max(0, min(h - 2 * half_h, cy - half_h))
    y1 = min(h, y0 + 2 * half_h)

    # Wrap longitude indices smoothly across the antimeridian
    xs = (np.arange(cx - half_w, cx + half_w) % w).astype(np.int64)
    patch = mosaic[y0:y1, xs, :]
    im = Image.fromarray(patch)
    return np.asarray(im.resize((out_size, out_size), Image.Resampling.LANCZOS))


def _has_cached_s2_mosaic(lat: float, lon: float) -> tuple[bool, int, int]:
    """Check whether all 16 tiles of the z10 Sentinel-2 4x4 mosaic exist offline."""
    if abs(lat) > sitetiles.MAX_SITE_LAT:
        return False, 0, 0
    x0, y0 = sitetiles.mosaic_origin(lat, lon)
    folder = sitetiles.CACHE / "s2" / str(sitetiles.DEM_ZOOM)
    if not folder.exists():
        return False, x0, y0
    for dy in range(sitetiles.MOSAIC):
        for dx in range(sitetiles.MOSAIC):
            if not (folder / f"{y0 + dy}_{x0 + dx}.jpg").exists():
                return False, x0, y0
    return True, x0, y0


def _load_s2_mosaic_patch(x0: int, y0: int, out_size: int = PATCH_SIZE) -> np.ndarray:
    folder = sitetiles.CACHE / "s2" / str(sitetiles.DEM_ZOOM)
    rows = []
    for dy in range(sitetiles.MOSAIC):
        row_tiles = []
        for dx in range(sitetiles.MOSAIC):
            with Image.open(folder / f"{y0 + dy}_{x0 + dx}.jpg") as im:
                row_tiles.append(np.asarray(im.convert("RGB")))
        rows.append(np.hstack(row_tiles))
    full = np.vstack(rows)
    return np.asarray(Image.fromarray(full).resize((out_size, out_size), Image.Resampling.LANCZOS))


def _cached_thumb_path(lat: float, lon: float) -> Path | None:
    """Return cached 320x320 Blue Marble thumbnail path if present for (lat, lon)."""
    # Snap to nearest 0.5-deg cell centre (x.25 or x.75) matching src/acquire/thumbs.py
    c_lat = math.floor(lat * 2.0) / 2.0 + 0.25
    c_lon = math.floor(lon * 2.0) / 2.0 + 0.25
    candidate = THUMBS_DIR / f"bm_{c_lat:+07.2f}_{c_lon:+08.2f}.jpg"
    return candidate if candidate.exists() else None


def load_planetary_patch(
    body: str,
    lat: float,
    lon: float,
    window_deg: float = 12.0,
    out_size: int = PATCH_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an offline planetary reference patch and its full provenance metadata."""
    key = body.strip().lower()
    if key not in PLANETARY_META:
        raise ImageFeatureError(f"unsupported planetary body {body!r}; expected 'moon' or 'mars'")
    meta = PLANETARY_META[key]
    mosaic = _load_basemap_array(str(WEB_ASSETS / meta["file"]))
    patch = _crop_equirectangular_patch(mosaic, lat, lon, window_deg=window_deg, out_size=out_size)
    info: dict[str, Any] = {
        "source_key": f"planet:{key}:{lat:.3f}:{lon:.3f}:w{window_deg:.1f}",
        "body": key.title(),
        "lat": round(float(lat), 4),
        "lon": round(float(lon), 4),
        "dataset_id": meta["dataset_id"],
        "source_url": meta["source_url"],
        "sensor": meta["sensor"],
        "acquisition_date": meta["acquisition_date"],
        "resolution_note": meta["resolution_note"],
        "image_tier": "planetary_global_mosaic",
        "width": int(patch.shape[1]),
        "height": int(patch.shape[0]),
    }
    return patch, info


def load_earth_patch(
    lat: float,
    lon: float,
    image_tier: str = "auto",
    window_deg: float = 6.0,
    out_size: int = PATCH_SIZE,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Load an offline Earth candidate patch according to the requested tier policy.

    image_tier:
      - "auto": Tier 1 (Sentinel-2 z10) -> Tier 2 (Blue Marble thumb) -> Tier 3 (Blue Marble HD)
      - "high_res_only": Tier 1 (Sentinel-2 z10) only; returns (None, metadata) when unavailable.
      - "global_hd": Tier 3 (Blue Marble HD 8192x4096) for uniform scale across all Earth cells.
    """
    if image_tier not in {"auto", "high_res_only", "global_hd"}:
        raise ImageFeatureError(f"unknown image_tier {image_tier!r}")

    if image_tier in {"auto", "high_res_only"}:
        ok_s2, x0, y0 = _has_cached_s2_mosaic(lat, lon)
        if ok_s2:
            patch = _load_s2_mosaic_patch(x0, y0, out_size=out_size)
            px_m = round(float(terrain.pixel_size_m(sitetiles.DEM_ZOOM, np.array([lat]))[0]), 1)
            return patch, {
                "source_key": f"earth:s2:{x0}:{y0}",
                "body": "Earth",
                "lat": round(float(lat), 4),
                "lon": round(float(lon), 4),
                "dataset_id": "eox_s2cloudless_2020_z10",
                "source_url": "https://s2maps.eu/",
                "sensor": "Copernicus Sentinel-2 Cloudless (EOxCloudless 2020)",
                "acquisition_date": "2020 composite",
                "resolution_note": f"Zoom 10 mosaic (~{px_m} m/px native, resized to {out_size}x{out_size})",
                "image_tier": "sentinel2_z10",
                "available": True,
                "width": int(patch.shape[1]),
                "height": int(patch.shape[0]),
            }
        if image_tier == "high_res_only":
            return None, {
                "source_key": f"earth:missing:{lat:.2f}:{lon:.2f}",
                "body": "Earth",
                "lat": round(float(lat), 4),
                "lon": round(float(lon), 4),
                "dataset_id": "eox_s2cloudless_2020_z10",
                "source_url": "https://s2maps.eu/",
                "sensor": "Copernicus Sentinel-2 Cloudless (not cached for this cell)",
                "acquisition_date": None,
                "resolution_note": "High-resolution Sentinel-2 tiles not cached offline for this coordinate.",
                "image_tier": "unavailable",
                "available": False,
            }

    if image_tier == "auto":
        thumb = _cached_thumb_path(lat, lon)
        if thumb is not None:
            with Image.open(thumb) as im:
                patch = np.asarray(im.convert("RGB").resize((out_size, out_size), Image.Resampling.LANCZOS))
            return patch, {
                "source_key": f"earth:thumb:{thumb.stem}",
                "body": "Earth",
                "lat": round(float(lat), 4),
                "lon": round(float(lon), 4),
                "dataset_id": "nasa_gibs_blue_marble_thumb",
                "source_url": "https://nasa-gibs.github.io/gibs-api-docs/available-visualizations/",
                "sensor": "NASA Blue Marble Cached Cell Thumbnail (320x320)",
                "acquisition_date": "2004 composite",
                "resolution_note": f"Cached regional cell thumbnail (resized to {out_size}x{out_size})",
                "image_tier": "bluemarble_thumb",
                "available": True,
                "width": int(patch.shape[1]),
                "height": int(patch.shape[0]),
            }

    # Tier 3: Global NASA Blue Marble HD (8192x4096) — covers 100% of Earth's land cells
    hd_path = WEB_ASSETS / EARTH_HD_META["file"]
    if not hd_path.exists():
        hd_path = WEB_ASSETS / "earth.jpg"
    mosaic = _load_basemap_array(str(hd_path))
    patch = _crop_equirectangular_patch(mosaic, lat, lon, window_deg=window_deg, out_size=out_size)
    return patch, {
        "source_key": f"earth:bmhd:{lat:.2f}:{lon:.2f}:w{window_deg:.1f}",
        "body": "Earth",
        "lat": round(float(lat), 4),
        "lon": round(float(lon), 4),
        "dataset_id": EARTH_HD_META["dataset_id"],
        "source_url": EARTH_HD_META["source_url"],
        "sensor": EARTH_HD_META["sensor"],
        "acquisition_date": EARTH_HD_META["acquisition_date"],
        "resolution_note": EARTH_HD_META["resolution_note"],
        "image_tier": "bluemarble_hd",
        "available": True,
        "width": int(patch.shape[1]),
        "height": int(patch.shape[0]),
    }


def validate_and_preprocess(
    img: np.ndarray,
    preprocess_op: str | None = None,
    preprocess_params: dict[str, Any] | None = None,
    normalize_contrast: bool = True,
    target_size: int = PATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Validate image, build no-data mask, optionally apply DIP op, and return grayscale.

    Returns (orig_rgb_u8, proc_rgb_u8, valid_mask_bool, preprocess_meta).
    """
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim not in (2, 3):
        raise ImageFeatureError(f"empty or unsupported image array with shape {arr.shape}")
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ImageFeatureError(f"image too small ({arr.shape[1]}x{arr.shape[0]}); minimum is 8x8")

    # Track non-finite (NaN / Inf) pixels as no-data before conversion
    if np.issubdtype(arr.dtype, np.floating):
        finite_mask = np.isfinite(arr) if arr.ndim == 2 else np.all(np.isfinite(arr[..., :3]), axis=-1)
        clean = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    else:
        finite_mask = np.ones(arr.shape[:2], dtype=bool)
        clean = arr

    rgb = dip.ensure_rgb_uint8(clean)
    if rgb.shape[0] != target_size or rgb.shape[1] != target_size:
        rgb = np.asarray(Image.fromarray(rgb).resize((target_size, target_size), Image.Resampling.LANCZOS))
        mask_im = Image.fromarray(finite_mask.astype(np.uint8) * 255).resize(
            (target_size, target_size), Image.Resampling.NEAREST
        )
        finite_mask = np.asarray(mask_im) > 0

    nodata_frac = 1.0 - float(finite_mask.mean())
    if not np.any(finite_mask):
        raise ImageFeatureError("image contains 100% no-data / non-finite pixels")

    # Optional explicit DIP preprocessing operation (reusing src/compute/dip.py)
    if preprocess_op and preprocess_op != "none":
        if preprocess_op not in dip.OPERATIONS:
            raise ImageFeatureError(f"unknown preprocessing operation {preprocess_op!r}")
        res = dip.apply_operation(rgb, preprocess_op, preprocess_params or {})
        import base64
        import io

        with Image.open(io.BytesIO(base64.b64decode(res["processed_png_b64"]))) as pim:
            proc_rgb = np.asarray(pim.convert("RGB"))
    elif normalize_contrast:
        # Gentle 2-98% percentile stretch only for feature comparability (preserves orig_rgb)
        out = np.zeros_like(rgb, dtype=np.float64)
        for ch in range(3):
            channel = rgb[..., ch].astype(np.float64)
            vals = channel[finite_mask]
            lo_v, hi_v = float(np.percentile(vals, 2.0)), float(np.percentile(vals, 98.0))
            if hi_v - lo_v > 1e-6:
                out[..., ch] = np.clip((channel - lo_v) / (hi_v - lo_v), 0.0, 1.0) * 255.0
            else:
                out[..., ch] = channel
        proc_rgb = dip.ensure_rgb_uint8(out)
    else:
        proc_rgb = rgb.copy()

    meta = {
        "operation": preprocess_op or ("contrast_stretch" if normalize_contrast else "none"),
        "params": preprocess_params or ({"low_pct": 2, "high_pct": 98} if normalize_contrast and not preprocess_op else {}),
        "target_size": target_size,
        "nodata_fraction": round(nodata_frac, 6),
        "valid_pixels": int(finite_mask.sum()),
        "total_pixels": int(finite_mask.size),
    }
    return rgb, proc_rgb, finite_mask, meta


def extract_image_features(
    img: np.ndarray,
    preprocess_op: str | None = None,
    preprocess_params: dict[str, Any] | None = None,
    normalize_contrast: bool = True,
) -> dict[str, Any]:
    """Extract the full deterministic multi-domain feature vector for an image."""
    _orig_rgb, proc_rgb, valid_mask, prep_meta = validate_and_preprocess(
        img,
        preprocess_op=preprocess_op,
        preprocess_params=preprocess_params,
        normalize_contrast=normalize_contrast,
    )
    gray = dip.to_grayscale(proc_rgb)

    # 1. Texture (GLCM + LBP + multi-scale variance)
    texture = texture_analysis.analyze_texture(gray, mask=valid_mask)

    # 2. Edge features (reusing dip.canny_edges + Sobel)
    clean_gray = np.where(valid_mask, gray, float(np.mean(gray[valid_mask])))
    sobel_x = ndimage.sobel(clean_gray, axis=1) / 8.0
    sobel_y = ndimage.sobel(clean_gray, axis=0) / 8.0
    sobel_mag = np.hypot(sobel_x, sobel_y)
    canny = dip.canny_edges(clean_gray, sigma=1.4, low_ratio=0.08, high_ratio=0.20)
    edge_density = float((canny[valid_mask] > 0).mean())
    sobel_mean = float(np.mean(sobel_mag[valid_mask])) / 255.0
    sobel_p90 = float(np.percentile(sobel_mag[valid_mask], 90)) / 255.0
    # 8-bin gradient orientation histogram (weighted by magnitude)
    orient = (np.degrees(np.arctan2(sobel_y, sobel_x)) + 180.0) % 180.0
    o_hist, _ = np.histogram(orient[valid_mask], bins=8, range=(0.0, 180.0), weights=sobel_mag[valid_mask])
    o_sum = float(o_hist.sum())
    orient_hist = [round(float(x) / o_sum, 6) for x in o_hist] if o_sum > 1e-9 else [0.125] * 8
    edge = {
        "canny_edge_density": round(edge_density, 6),
        "sobel_mean": round(sobel_mean, 6),
        "sobel_p90": round(sobel_p90, 6),
        "orientation_hist": orient_hist,
    }

    # 3. Morphology & terrain features (roughness, gradient hist, granulometry, candidate circular features)
    morphology = morphology_analysis.analyze_morphology(gray, mask=valid_mask)

    # 4. Frequency domain (2D FFT low/mid/high energy, radial profile, spectral entropy)
    frequency = frequency_analysis.analyze_frequency(gray, mask=valid_mask)

    # 5. Intensity histogram & global statistics (32-bin normalized histogram + entropy + contrast)
    vals = np.clip(gray[valid_mask], 0.0, 255.0)
    h32, _ = np.histogram(vals, bins=32, range=(0.0, 256.0))
    h_sum = float(h32.sum())
    hist32 = [round(float(c) / h_sum, 6) for c in h32] if h_sum > 0 else [0.0] * 32
    stats = dip.image_stats(vals)
    histogram = {
        "bins_32": hist32,
        "entropy_bits": stats["entropy_bits"],
        "rms_contrast": stats["rms_contrast"],
        "mean": stats["mean"],
        "std": stats["std"],
    }

    return {
        "feature_version": FEATURE_VERSION,
        "preprocessing": prep_meta,
        "texture": texture,
        "edge": edge,
        "morphology": morphology,
        "frequency": frequency,
        "histogram": histogram,
    }


# ---------------------------------------------------------------------------
# Dataset-aware bounded LRU cache for extracted feature vectors
# ---------------------------------------------------------------------------

_FEATURE_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _cache_key(
    dataset_id: str,
    source_key: str,
    preprocess_op: str | None,
    preprocess_params: dict[str, Any] | None,
    normalize_contrast: bool,
) -> str:
    payload = json.dumps(
        {
            "v": FEATURE_VERSION,
            "d": dataset_id,
            "s": source_key,
            "op": preprocess_op or "none",
            "p": preprocess_params or {},
            "nc": normalize_contrast,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cached_extract_features(
    img: np.ndarray,
    dataset_id: str,
    source_key: str,
    preprocess_op: str | None = None,
    preprocess_params: dict[str, Any] | None = None,
    normalize_contrast: bool = True,
) -> dict[str, Any]:
    """Extract features with dataset-aware, parameter-aware LRU caching."""
    key = _cache_key(dataset_id, source_key, preprocess_op, preprocess_params, normalize_contrast)
    hit = _FEATURE_CACHE.get(key)
    if hit is not None:
        _FEATURE_CACHE.move_to_end(key)
        return hit
    feats = extract_image_features(
        img,
        preprocess_op=preprocess_op,
        preprocess_params=preprocess_params,
        normalize_contrast=normalize_contrast,
    )
    _FEATURE_CACHE[key] = feats
    if len(_FEATURE_CACHE) > MAX_FEATURE_CACHE:
        _FEATURE_CACHE.popitem(last=False)
    return feats


def feature_cache_stats() -> dict[str, int]:
    return {"entries": len(_FEATURE_CACHE), "max_entries": MAX_FEATURE_CACHE}
