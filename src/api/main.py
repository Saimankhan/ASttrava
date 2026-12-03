"""HTTP API for the Earth-analogue finder.

Run with::

    uvicorn src.api.main:app --reload

Every endpoint is a thin wrapper over :mod:`src.compute.similarity`,
:mod:`src.compute.validation` and the deterministic explainer in
:mod:`src.agents.rationale`; nothing here calls a model or the network. Score
surfaces and predictor grids are transferred as base64-encoded little-endian
float32 so the browser can decode them into a ``Float32Array`` without a parser.
"""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import re
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated, Any

import numpy as np
import zarr
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field
from starlette.responses import FileResponse
from starlette.staticfiles import StaticFiles

from src.acquire import peek, sitetiles, thumbs, tiles
from src.acquire.download import REPO_ROOT, FetchError, offline_mode
from src.agents.rationale import explain_cell, load_targets
from src.compute import (
    countries,
    datachecks,
    dip,
    feature_fusion,
    frequency_analysis,
    image_features,
    image_similarity,
    qualification,
    robustness,
    terrain,
    texture_analysis,
    traverse,
    validation,
)
from src.compute.gazetteer import Gazetteer, default_gazetteer
from src.compute.similarity import (
    CRITERIA,
    DEFAULT_WEIGHTS,
    CriterionRange,
    SimilarityError,
    SimilarityResult,
    compute_similarity,
    load_normalization,
    normalize_weights_report,
    rank_top,
    valid_mask,
)

# Windows can map .js to text/plain in the registry, which browsers reject for
# module scripts and which silently disables the cinematic Home. Pin the types.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")

STACK_PATH = REPO_ROOT / "cache" / "predictors.zarr"
TERRAIN_DATASET_ID = "aws_terrain_tiles_terrarium"   # as in data/normalization.json
# Confidence assumed for values a user types into a custom profile (tolerance and noise).
CUSTOM_CONFIDENCE = "medium"
NORM_PATH = REPO_ROOT / "data" / "normalization.json"
WEB_PATH = REPO_ROOT / "web"
LST_SOURCES = {0: None, 1: "MODIS LST", 2: "NASA POWER TS_RANGE fit"}
BASEMAPS = {
    "earth": {
        "credit": "NASA Blue Marble (shaded relief and bathymetry) via NASA GIBS",
        "url": "https://nasa-gibs.github.io/gibs-api-docs/available-visualizations/",
    },
    "moon": {
        "credit": "NASA Moon Trek, LRO WAC Global Mosaic",
        "url": "https://trek.nasa.gov/moon/",
    },
    "mars": {
        "credit": "NASA Mars Trek, Viking MDIM 2.1 Colour Mosaic",
        "url": "https://trek.nasa.gov/mars/",
    },
}


def _predictor_sources() -> dict[str, dict[str, str]]:
    """dataset_id and source_url for every criterion, from data/normalization.json."""
    raw = json.loads(NORM_PATH.read_text(encoding="utf-8"))["criteria"]
    return {
        key: {"dataset_id": raw[key]["source_dataset_id"], "source_url": raw[key]["source_url"]}
        for key in CRITERIA
    }


SOURCES = _predictor_sources()


@asynccontextmanager
async def _lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
    """Warm the robustness cache for every target under the interface defaults, in a
    background thread, so the first stability badges appear without a delay."""

    def warm() -> None:
        try:
            for target_id in _targets():
                robustness_report(ScoreRequest(target_id=target_id, **UI_DEFAULTS))
        except Exception:  # warming is best effort
            pass

    # EAF_WARM=0 skips this on slow machines (the badges then compute on first use).
    if os.environ.get("EAF_WARM", "1") != "0":
        threading.Thread(target=warm, daemon=True).start()
    yield


# The ranking settings the web interface starts with (web/app.js scoreRequest).
UI_DEFAULTS: dict[str, Any] = {
    "top_k": 20,
    "min_separation_cells": 3,
    "new_only": True,
    "min_distance_km": 800.0,
    "max_per_country": 2,
    "tolerance": 0.0,
}

app = FastAPI(
    lifespan=_lifespan,
    title="Astrava",
    version="2.0.0",
    description=(
        "Deterministic multi-criteria similarity between Moon and Mars base-site "
        "targets and Earth's land surface, scored on a 0.5 degree grid."
    ),
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ScoreRequest(BaseModel):
    """Body for :func:`score`."""

    target_id: str | None = Field(
        default=None, description="Key into data/targets.json; ignored when criteria is given."
    )
    criteria: dict[str, float | None] | None = Field(
        default=None,
        description="Explicit target profile overriding target_id; null = criterion not used.",
    )
    body: str | None = Field(
        default=None, description="Moon or Mars, for validating a custom profile."
    )
    weights: dict[str, Annotated[float, Field(le=100.0)]] | None = Field(
        default=None, description="Per-criterion weights (each at most 100)."
    )
    top_k: int = Field(default=20, ge=1, le=500)
    min_separation_cells: int = Field(
        default=2, ge=0, le=20, description="Suppress near-duplicate winners."
    )
    include_field: bool = Field(
        default=False, description="Also return the whole score surface (base64 float32)."
    )
    tolerance: float = Field(
        default=0.0,
        ge=0.0,
        le=3.0,
        description=(
            "Permissible error: multiplies each criterion's confidence-based error "
            "(robustness.NOISE x range) into a full-match band. 0 = exact targets."
        ),
    )
    new_only: bool = Field(
        default=False, description="Rank only cells more than 500 km from any known analog."
    )
    max_per_country: int = Field(
        default=0, ge=0, le=20, description="At most this many results per country (0 = no cap)."
    )
    min_distance_km: float = Field(
        default=0.0, ge=0.0, le=5000.0, description="Minimum great-circle distance between results."
    )
    scoring_mode: str = Field(
        default="environmental",
        description="Ranking mode: 'environmental' (default), 'image', or 'integrated'.",
    )
    alpha: float | None = Field(
        default=None,
        description="Environmental weight in integrated mode (alpha + beta = 1; default 0.60).",
    )
    beta: float | None = Field(
        default=None,
        description="Image processing weight in integrated mode (alpha + beta = 1; default 0.40).",
    )
    image_tier: str = Field(
        default="auto",
        description="Earth imagery policy: 'auto', 'high_res_only', or 'global_hd'.",
    )
    missing_modality: str = Field(
        default="unavailable",
        description="Missing image policy: 'unavailable' or 'fallback_environmental'.",
    )
    image_weights: dict[str, float] | None = Field(
        default=None,
        description="Optional per-group image feature weights (texture, edge, morphology, frequency, histogram).",
    )


class _State:
    """Lazily loaded, process-wide read-only cache."""

    def __init__(self) -> None:
        self._load_lock = threading.Lock()
        self.stack: dict[str, np.ndarray] | None = None
        self.lst_source: np.ndarray | None = None
        self.attrs: dict[str, Any] = {}
        self.ranges: dict[str, CriterionRange] | None = None
        self.targets: dict[str, dict[str, Any]] | None = None
        self.catalog: dict[str, Any] | None = None
        self.gazetteer: Gazetteer | None = None

    def load(self) -> None:
        if self.stack is not None:
            return
        with self._load_lock:
            if self.stack is None:
                self._load()

    def _load(self) -> None:
        if not STACK_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"{STACK_PATH.relative_to(REPO_ROOT)} is missing. "
                    "Run `python -m src.acquire.build_predictor_stack` first."
                ),
            )
        root = zarr.open_group(str(STACK_PATH), mode="r")
        stack = {key: np.asarray(root[key][:], dtype=np.float64) for key in CRITERIA}
        self.lst_source = np.asarray(root["lst_source"][:]) if "lst_source" in root else None
        self.attrs = dict(root.attrs)
        self.ranges = load_normalization()
        self.targets = load_targets(ranges=self.ranges)
        self.catalog = validation.load_catalog()
        try:
            self.gazetteer = default_gazetteer(offline=offline_mode())
        except Exception:  # any failure simply disables labels
            self.gazetteer = None
        # Publish the ready flag only after all dependent state is initialized.
        self.stack = stack

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        self.load()
        assert self.stack is not None
        return self.stack


STATE = _State()


def _ranges() -> dict[str, CriterionRange]:
    STATE.load()
    assert STATE.ranges is not None
    return STATE.ranges


def _targets() -> dict[str, dict[str, Any]]:
    STATE.load()
    assert STATE.targets is not None
    return STATE.targets


def _catalog() -> dict[str, Any]:
    STATE.load()
    assert STATE.catalog is not None
    return STATE.catalog


def _encode(values: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(values, dtype="<f4").tobytes()).decode("ascii")


def _field(values: np.ndarray) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    return {
        "shape": list(values.shape),
        "encoding": "float32-le-base64",
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
        "data": _encode(values),
    }


def _cell_centre(row: int, col: int) -> tuple[float, float]:
    return 90.0 - (row + 0.5) * 0.5, -179.75 + col * 0.5


def _target_profile(request: ScoreRequest) -> tuple[dict[str, float | None], str | None]:
    if request.criteria is not None:
        missing = [key for key in CRITERIA if key not in request.criteria]
        if missing:
            raise HTTPException(status_code=422, detail=f"criteria missing {missing}")
        unknown = set(request.criteria) - set(CRITERIA)
        if unknown:
            raise HTTPException(status_code=422, detail=f"unknown criteria {sorted(unknown)}")
        return {key: _optional(request.criteria[key]) for key in CRITERIA}, None
    if not request.target_id:
        raise HTTPException(status_code=422, detail="provide target_id or criteria")
    targets = _targets()
    if request.target_id not in targets:
        raise HTTPException(status_code=404, detail=f"unknown target {request.target_id!r}")
    entry = targets[request.target_id]
    profile = {key: _optional(entry["criteria"][key]["value"]) for key in CRITERIA}
    return profile, request.target_id


def _custom_entry(profile: dict[str, float]) -> dict[str, Any]:
    """Synthetic target record so custom profiles still get a provenance-backed rationale."""
    return {
        "id": "__custom__",
        "name": "Custom profile",
        "short_name": "the custom profile",
        "body": "user supplied",
        "criteria": {
            key: {
                "value": profile[key],
                "dataset_id": "user_entered",
                "source_url": "",   # typed by the user: there is no external source
                "confidence": CUSTOM_CONFIDENCE,
                "definition_note": "",
                "unit": "",
            }
            for key in CRITERIA
        },
        "units_note": (
            "Custom profile set by the user. Treat the ranking as a screening tool, "
            "not a site survey."
        ),
        "source_url": "",
    }


def _country_of(lat: float, lon: float) -> str | None:
    """Country whose borders contain the cell (Natural Earth admin-0), if any."""
    try:
        return countries.country_at(lat, lon, offline=offline_mode())
    except Exception:  # boundary file unavailable: fall back to the nearest place
        return None


def _label_for(lat: float, lon: float) -> dict[str, Any]:
    if STATE.gazetteer is None:
        return {"text": f"{lat:.2f}, {lon:.2f}", "kind": "coordinates", "source": "grid"}
    label = STATE.gazetteer.label(lat, lon).as_dict()
    # The nearest town can be across a border; the polygon test is authoritative.
    country = _country_of(lat, lon)
    if country:
        label["country"] = country
    return label


def _target_weights(target_id: str | None) -> dict[str, float]:
    """Global defaults overlaid with the target's own default weights."""
    weights = dict(DEFAULT_WEIGHTS)
    if target_id:
        weights.update(_targets()[target_id].get("weights", {}))
    return weights


def _tolerances(request: ScoreRequest, target_id: str | None) -> dict[str, float]:
    """Full-match band per criterion: permissible-error x confidence noise x range."""
    if request.tolerance <= 0:
        return {}
    ranges = _ranges()
    criteria = _targets()[target_id]["criteria"] if target_id else {}
    out = {}
    for key in CRITERIA:
        confidence = str(criteria.get(key, {}).get("confidence", CUSTOM_CONFIDENCE))
        noise = robustness.NOISE.get(confidence, robustness.NOISE["medium"])
        out[key] = request.tolerance * noise * ranges[key].span
    return out


def _score(
    request: ScoreRequest,
) -> tuple[SimilarityResult, dict[str, float | None], str | None]:
    profile, target_id = _target_profile(request)
    weights = {**_target_weights(target_id), **(request.weights or {})}
    try:
        result = compute_similarity(
            STATE.arrays, profile, weights, _ranges(), _tolerances(request, target_id)
        )
    except SimilarityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result, profile, target_id


_NOVELTY_KM: list[np.ndarray] = []


def _novelty_km() -> np.ndarray:
    """Cached distance from each cell to the nearest known-analog footprint."""
    if not _NOVELTY_KM:
        _NOVELTY_KM.append(validation.distance_grid(_catalog()))
    return _NOVELTY_KM[0]


def _shortfall(request: ScoreRequest, returned: int) -> str | None:
    """Why fewer sites came back than were asked for, if they did."""
    if returned >= request.top_k:
        return None
    limits = []
    if request.new_only:
        limits.append("new sites only")
    if request.min_distance_km:
        limits.append(f"at least {request.min_distance_km:.0f} km apart")
    if request.max_per_country:
        limits.append(f"at most {request.max_per_country} per country")
    rule = ", ".join(limits) if limits else "the minimum separation"
    return f"Only {returned} of {request.top_k} requested sites meet these rules: {rule}."


def _country_key(lat: float, lon: float) -> str:
    """Key for the per-country cap: the country containing the cell."""
    country = _country_of(lat, lon)
    if country:
        return country
    label = _label_for(lat, lon)
    return str(label.get("country") or label.get("region") or "unknown")


def _rank(result: SimilarityResult, mask: np.ndarray, request: ScoreRequest) -> list[int]:
    """Ranked cell indices with the request's separation, novelty and region rules."""
    if not request.new_only and not request.max_per_country and not request.min_distance_km:
        return rank_top(
            result.score, mask, k=request.top_k, min_separation_cells=request.min_separation_cells
        )
    values = np.where(mask, result.score, -np.inf).ravel()
    order = np.argsort(-values, kind="stable")
    width = result.score.shape[1]
    sep = request.min_separation_cells
    chosen: list[int] = []
    per_region: dict[str, int] = {}
    for scanned, index in enumerate(order):
        if len(chosen) >= request.top_k or scanned > 60000 or not np.isfinite(values[index]):
            break
        row, col = divmod(int(index), width)
        if any(
            abs(row - r) <= sep and abs(col - c) <= sep
            for r, c in (divmod(i, width) for i in chosen)
        ):
            continue
        lat, lon = _cell_centre(row, col)
        if request.min_distance_km and any(
            validation.haversine_km(lat, lon, *_cell_centre(*divmod(i, width)))
            < request.min_distance_km
            for i in chosen
        ):
            continue
        if request.new_only and _novelty_km()[row, col] <= validation.NEAR_KM:
            continue
        if request.max_per_country:
            region = _country_key(lat, lon)
            if per_region.get(region, 0) >= request.max_per_country:
                continue
            per_region[region] = per_region.get(region, 0) + 1
        chosen.append(int(index))
    return chosen


def _lst_source(row: int, col: int) -> str | None:
    if STATE.lst_source is None:
        return None
    return LST_SOURCES.get(int(STATE.lst_source[row, col]))


def _explain_context(
    request: ScoreRequest, profile: dict[str, float], target_id: str | None
) -> tuple[dict[str, Any], str, dict[str, Any], str]:
    """Target record, explainer id/catalogue and body for a scoring request."""
    if target_id:
        catalogue = _targets()
        entry = catalogue[target_id]
        return entry, target_id, catalogue, str(entry["body"])
    entry = _custom_entry(profile)
    return entry, "__custom__", {"__custom__": entry}, request.body or ""


def _result_row(
    result: SimilarityResult,
    rank: int | None,
    index: int,
    entry: dict[str, Any],
    explain_id: str,
    explain_targets: dict[str, Any],
    finite_sorted: np.ndarray,
) -> dict[str, Any]:
    """Everything the interface shows about one scored cell."""
    stack = STATE.arrays
    shape = result.score.shape
    row, col = divmod(index, shape[1])
    lat, lon = _cell_centre(row, col)
    label = _label_for(lat, lon)
    value = float(result.score[row, col])
    rationale = explain_cell(
        result, stack, explain_id, index, None, grid_shape=shape, targets=explain_targets
    ).as_dict()
    rationale["headline"] = (
        f"Scores {value:.0%} against {entry['short_name']} ({entry['body']}) - {label['text']}."
    )
    percentile = 100.0 * np.searchsorted(finite_sorted, value, side="left") / finite_sorted.size
    return {
        "rank": rank,
        "index": index,
        "row": row,
        "col": col,
        "lat": round(lat, 3),
        "lon": round(lon, 3),
        "score": round(value, 6),
        "percentile": round(float(percentile), 2),
        "label": label,
        "novelty": validation.novelty(lat, lon, _catalog()),
        "values": {key: _round(stack[key][row, col]) for key in CRITERIA},
        "similarities": {key: _round(result.similarities[key][row, col]) for key in CRITERIA},
        "lst_source": _lst_source(row, col),
        "rationale": rationale,
        "readiness": {
            cat["id"]: cat["verdict"]
            for cat in qualification.assess(
                {key: stack[key][row, col] for key in CRITERIA}, lat, _ranges(), SOURCES
            )
        },
    }


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Readiness probe: stack present, offline flag, grid shape."""
    try:
        stack = STATE.arrays
    except HTTPException as exc:
        return {"ok": False, "detail": exc.detail}
    mask = valid_mask(stack)
    return {
        "ok": True,
        "offline": offline_mode(),
        "shape": list(next(iter(stack.values())).shape),
        "candidate_cells": int(mask.sum()),
        "criteria": list(CRITERIA),
        "gazetteer": STATE.gazetteer is not None,
        "built_utc": STATE.attrs.get("created_utc"),
    }


@app.get("/api/criteria")
def criteria() -> dict[str, Any]:
    """Normalisation ranges, Earth envelope, units and the default weight shares."""
    ranges = _ranges()
    return {
        "criteria": [
            {
                "key": key,
                "label": ranges[key].label,
                "unit": ranges[key].unit,
                "description": ranges[key].description,
                "min": ranges[key].min,
                "max": ranges[key].max,
                "earth_min": ranges[key].earth_min,
                "earth_max": ranges[key].earth_max,
                **SOURCES[key],
            }
            for key in CRITERIA
        ],
        "weights": normalize_weights_report(ranges=ranges),
    }


@app.get("/api/targets")
def targets() -> dict[str, Any]:
    """The extraterrestrial base-site target profiles, with Earth-effective values."""
    ranges = _ranges()
    out = []
    for entry in _targets().values():
        criteria_out = {}
        for key, meta in entry["criteria"].items():
            value = _optional(meta["value"])
            criteria_out[key] = {
                **meta,
                "effective_value": (
                    None if value is None else round(ranges[key].effective_target(value), 4)
                ),
            }
        out.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "short_name": entry["short_name"],
                "body": entry["body"],
                "latitude": entry["latitude"],
                "longitude": entry["longitude"],
                "summary": entry["summary"],
                "source_url": entry["source_url"],
                "source_label": entry.get("source_label"),
                "trek_url": entry.get("trek_url"),
                "group": entry.get("group", entry["body"]),
                "location_note": entry.get("location_note"),
                "validation_tag": entry.get("validation_tag"),
                "default_weights": _target_weights(entry["id"]),
                "criteria": criteria_out,
            }
        )
    return {"targets": out}


@app.post("/api/score")
def score(request: ScoreRequest) -> dict[str, Any]:
    """Score every land cell against a target profile and rank the winners.

    Backward-compatible: defaults to ``scoring_mode="environmental"`` (existing
    Weighted Geometric Mean over 78,247 land cells). When ``scoring_mode`` is
    ``"image"`` or ``"integrated"``, evaluates cached Earth imagery for eligible
    candidates and fuses S_e and S_i via ``S_c = alpha * S_e + beta * S_i``.
    """
    try:
        alpha, beta = feature_fusion.resolve_weights(
            request.scoring_mode, alpha=request.alpha, beta=request.beta
        )
    except feature_fusion.FusionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if request.image_tier not in {"auto", "high_res_only", "global_hd"}:
        raise HTTPException(status_code=422, detail=f"unknown image_tier {request.image_tier!r}")
    if request.missing_modality not in feature_fusion.MISSING_POLICIES:
        raise HTTPException(
            status_code=422, detail=f"unknown missing_modality {request.missing_modality!r}"
        )

    stack = STATE.arrays
    result, profile, target_id = _score(request)

    mask = valid_mask(stack)
    entry, explain_id, explain_targets, body = _explain_context(request, profile, target_id)
    finite = np.sort(result.score[mask & np.isfinite(result.score)])

    if request.scoring_mode == "environmental":
        indices = _rank(result, mask, request)
        if not indices:
            raise HTTPException(status_code=404, detail="no scorable cells")
        results = [
            _result_row(result, rank, int(index), entry, explain_id, explain_targets, finite)
            for rank, index in enumerate(indices, start=1)
        ]
        payload: dict[str, Any] = {
            "target_id": target_id,
            "profile": profile,
            "effective_profile": {key: _optional(result.effective_target[key]) for key in CRITERIA},
            "weights": {key: result.weights[key] for key in CRITERIA},
            "score_range": [round(float(finite.min()), 6), round(float(finite.max()), 6)],
            "results": results,
            "requested": request.top_k,
            "shortfall": _shortfall(request, len(results)),
            "scoring_mode": "environmental",
            "fusion_weights": {"alpha": 1.0, "beta": 0.0},
            "filters": {
                "tolerance": request.tolerance,
                "new_only": request.new_only,
                "max_per_country": request.max_per_country,
                "min_distance_km": request.min_distance_km,
                "min_separation_cells": request.min_separation_cells,
            },
            "validation": (
                validation.validate(result.score, body, _catalog(), _validation_tag(target_id))
                if body
                else None
            ),
        }
        if request.include_field:
            payload["field"] = _field(result.score)
        return payload

    # Image-only or Integrated mode
    if body.lower() not in {"moon", "mars"}:
        raise HTTPException(
            status_code=422,
            detail="image and integrated scoring modes require a Moon or Mars reference target",
        )
    ref_lat = float(entry.get("latitude", 0.0))
    ref_lon = float(entry.get("longitude", 0.0))
    try:
        ref_rgb, ref_meta = image_features.load_planetary_patch(body, ref_lat, ref_lon)
        ref_feats = image_features.cached_extract_features(
            ref_rgb, ref_meta["dataset_id"], ref_meta["source_key"]
        )
    except image_features.ImageFeatureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Build an eligible candidate pool: top spatially-separated environmental candidates
    # plus all cached high-res Sentinel-2 sites so high-res sites are always evaluated.
    pool_size = max(60, min(160, request.top_k * 4))
    pool_indices = rank_top(
        result.score,
        mask,
        k=pool_size,
        min_separation_cells=max(2, request.min_separation_cells),
    )
    width = result.score.shape[1]
    seen_idx = set(pool_indices)
    for x0, y0 in _cached_mosaic_roots("s2"):
        lat_c = terrain.tile_to_lat(y0 + sitetiles.MOSAIC / 2.0, sitetiles.DEM_ZOOM)
        lon_c = terrain.tile_to_lon(x0 + sitetiles.MOSAIC / 2.0, sitetiles.DEM_ZOOM)
        r_c = max(0, min(result.score.shape[0] - 1, math.floor((90.0 - lat_c) * 2.0)))
        c_c = max(0, min(width - 1, math.floor((lon_c + 180.0) * 2.0)))
        flat_i = r_c * width + c_c
        if mask[r_c, c_c] and flat_i not in seen_idx:
            pool_indices.append(flat_i)
            seen_idx.add(flat_i)

    scored_pool: list[tuple[float, int, dict[str, Any], dict[str, Any] | None, dict[str, Any]]] = []
    image_available_count = 0
    high_res_count = 0

    for idx in pool_indices:
        r_i, c_i = divmod(int(idx), width)
        lat_i, lon_i = _cell_centre(r_i, c_i)
        se_i = float(result.score[r_i, c_i])
        earth_rgb, earth_meta = image_features.load_earth_patch(
            lat_i, lon_i, image_tier=request.image_tier
        )
        img_sim_out: dict[str, Any] | None = None
        si_i: float | None = None
        if earth_rgb is not None:
            image_available_count += 1
            if earth_meta.get("image_tier") == "sentinel2_z10":
                high_res_count += 1
            cand_feats = image_features.cached_extract_features(
                earth_rgb, earth_meta["dataset_id"], earth_meta["source_key"]
            )
            try:
                img_sim_out = image_similarity.compute_image_similarity(
                    ref_feats, cand_feats, weights=request.image_weights
                )
            except image_similarity.ImageSimilarityError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            si_i = float(img_sim_out["image_similarity"])

        fused = feature_fusion.fuse_scores(
            se=se_i,
            si=si_i,
            scoring_mode=request.scoring_mode,
            alpha=alpha,
            beta=beta,
            missing_modality=request.missing_modality,
        )
        if fused["available"] and fused["integrated_score"] is not None:
            scored_pool.append((float(fused["integrated_score"]), int(idx), fused, img_sim_out, earth_meta))

    # Sort descending by active mode score, then apply identical spatial/diversity rules
    scored_pool.sort(key=lambda item: (-item[0], item[1]))
    chosen_items: list[tuple[float, int, dict[str, Any], dict[str, Any] | None, dict[str, Any]]] = []
    per_region: dict[str, int] = {}
    sep = request.min_separation_cells

    for item in scored_pool:
        if len(chosen_items) >= request.top_k:
            break
        _, idx, _, _, _ = item
        r_i, c_i = divmod(idx, width)
        if any(
            abs(r_i - r_o) <= sep and abs(c_i - c_o) <= sep
            for r_o, c_o in (divmod(o[1], width) for o in chosen_items)
        ):
            continue
        lat_i, lon_i = _cell_centre(r_i, c_i)
        if request.min_distance_km and any(
            validation.haversine_km(lat_i, lon_i, *_cell_centre(*divmod(o[1], width)))
            < request.min_distance_km
            for o in chosen_items
        ):
            continue
        if request.new_only and _novelty_km()[r_i, c_i] <= validation.NEAR_KM:
            continue
        if request.max_per_country:
            region = _country_key(lat_i, lon_i)
            if per_region.get(region, 0) >= request.max_per_country:
                continue
            per_region[region] = per_region.get(region, 0) + 1
        chosen_items.append(item)

    results = []
    for rank, (active_score, idx, fused, img_sim_out, earth_meta) in enumerate(chosen_items, start=1):
        row = _result_row(result, rank, idx, entry, explain_id, explain_targets, finite)
        row["environmental_score"] = fused["environmental_score"]
        row["image_score"] = fused["image_score"]
        row["integrated_score"] = fused["integrated_score"]
        row["score"] = round(active_score, 4)
        row["scoring_mode"] = request.scoring_mode
        row["image_available"] = fused["image_score"] is not None
        row["image_tier"] = earth_meta.get("image_tier")
        row["image_dataset_id"] = earth_meta.get("dataset_id")
        row["image_components"] = img_sim_out["components"] if img_sim_out else None
        row["fusion"] = fused
        results.append(row)

    payload = {
        "target_id": target_id,
        "profile": profile,
        "effective_profile": {key: _optional(result.effective_target[key]) for key in CRITERIA},
        "weights": {key: result.weights[key] for key in CRITERIA},
        "score_range": [round(float(finite.min()), 6), round(float(finite.max()), 6)],
        "results": results,
        "requested": request.top_k,
        "shortfall": _shortfall(request, len(results)),
        "scoring_mode": request.scoring_mode,
        "fusion_weights": {"alpha": alpha, "beta": beta},
        "planetary_reference": ref_meta,
        "image_coverage": {
            "evaluated_candidates": len(pool_indices),
            "image_available_count": image_available_count,
            "high_res_sentinel2_count": high_res_count,
            "total_land_cells": int(mask.sum()),
            "image_tier_policy": request.image_tier,
            "missing_modality_policy": request.missing_modality,
            "note": (
                "Image similarity is computed on the evaluated candidate pool rather than "
                "all 78,247 land cells; high-resolution Sentinel-2 tiles are cached for 7 "
                "sites and Blue Marble HD/thumbnails cover remaining evaluated cells under 'auto'."
            ),
        },
        "filters": {
            "tolerance": request.tolerance,
            "new_only": request.new_only,
            "max_per_country": request.max_per_country,
            "min_distance_km": request.min_distance_km,
            "min_separation_cells": request.min_separation_cells,
        },
        "validation": (
            validation.validate(result.score, body, _catalog(), _validation_tag(target_id))
            if body
            else None
        ),
    }
    if request.include_field:
        payload["field"] = _field(result.score)
    return payload


def _robustness_key(request: ScoreRequest) -> str:
    """Cache key from the *resolved* request: the profile, the full weights after the
    target's defaults are applied, and the ranking rules. A request that spells out the
    default weights (as the web interface does) and one that omits them share a key."""
    profile, target_id = _target_profile(request)
    merged = {**_target_weights(target_id), **(request.weights or {})}
    return json.dumps(
        {
            "target": target_id,
            "profile": None if target_id else profile,
            "body": request.body,
            "weights": {key: float(merged.get(key, 0.0)) for key in CRITERIA},
            "rules": request.model_dump(
                include={"top_k", "min_separation_cells", "tolerance", "new_only",
                         "max_per_country", "min_distance_km"}
            ),
        },
        sort_keys=True,
    )


_ROBUSTNESS_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_ROBUSTNESS_LOCK = threading.Lock()
_ROBUSTNESS_LIMIT = 64


@app.post("/api/robustness")
def robustness_report(request: ScoreRequest) -> dict[str, Any]:
    """Uncertainty (Monte Carlo stability of the ranked sites) and sensitivity
    (validation with each criterion left out). Deterministic; cached per request."""
    key = _robustness_key(request)
    with _ROBUSTNESS_LOCK:
        if key in _ROBUSTNESS_CACHE:
            _ROBUSTNESS_CACHE.move_to_end(key)
            return _ROBUSTNESS_CACHE[key]
    stack = STATE.arrays
    result, profile, target_id = _score(request)
    mask = valid_mask(stack)
    indices = _rank(result, mask, request)
    entry, _, _, body = _explain_context(request, profile, target_id)
    confidence = {k: str(entry["criteria"][k].get("confidence", "medium")) for k in CRITERIA}
    weights = dict(result.weights)
    mc = robustness.stability(
        stack, profile, confidence, weights, _ranges(), indices, _tolerances(request, target_id)
    )
    sens = []
    if body:
        first_only = request.model_copy(update={"top_k": 1})

        def top_of(scored: SimilarityResult) -> int | None:
            ranked = _rank(scored, mask, first_only)
            return ranked[0] if ranked else None

        for row in robustness.sensitivity(
            stack,
            profile,
            weights,
            _ranges(),
            body,
            _validation_tag(target_id),
            mask,
            _catalog(),
            tolerance=_tolerances(request, target_id),
            top_of=top_of,
        ):
            top = row["top_index"]
            lat, lon = (
                _cell_centre(*divmod(top, result.score.shape[1]))
                if top is not None
                else (None, None)
            )
            sens.append(
                {
                    "without": row["without"],
                    "label": _ranges()[row["without"]].label,
                    "auc": row["auc"],
                    "top_site": _label_for(lat, lon)["text"] if lat is not None else None,
                    "top_unchanged": top == (indices[0] if indices else None),
                }
            )
    payload = {
        "method": robustness.__doc__.strip(),
        "stability": {str(i): s for i, s in zip(indices, mc["stability"], strict=True)},
        "runs": mc["runs"],
        "seed": mc["seed"],
        "noise": mc["noise"],
        "top_share": mc["top_share"],
        "sensitivity": sens,
    }
    with _ROBUSTNESS_LOCK:
        _ROBUSTNESS_CACHE[key] = payload
        _ROBUSTNESS_CACHE.move_to_end(key)
        while len(_ROBUSTNESS_CACHE) > _ROBUSTNESS_LIMIT:
            _ROBUSTNESS_CACHE.popitem(last=False)
    return payload


_DATACHECKS: list[list[dict[str, Any]]] = []
_DATACHECKS_LOCK = threading.Lock()


@app.get("/api/datachecks")
def data_checks() -> dict[str, Any]:
    """Do independent datasets agree where physics says they must? (Spearman rho)"""
    with _DATACHECKS_LOCK:   # two first requests must not both compute and append
        if not _DATACHECKS:
            derived = REPO_ROOT / "cache" / "derived"
            arrays = {
                name: np.load(derived / f"{name}.npy").astype(np.float64)
                for name in ("lst_modis", "power_ts_range")
            }
            arrays.update({key: STATE.arrays[key] for key in CRITERIA})
            lat = 90.0 - (np.arange(360) + 0.5) * 0.5
            arrays["abs_latitude"] = np.repeat(np.abs(lat)[:, None], 720, axis=1)
            land = np.load(derived / "land_fraction.npy") >= 0.5
            _DATACHECKS.append(datachecks.run(arrays, land))
    return {"method": datachecks.__doc__.strip(), "checks": _DATACHECKS[0]}


@app.post("/api/explain")
def explain(
    request: ScoreRequest,
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
) -> dict[str, Any]:
    """The full breakdown for any clicked location, same shape as a ranked result."""
    stack = STATE.arrays
    result, profile, target_id = _score(request)
    row = min(max(int((90.0 - lat) // 0.5), 0), 359)
    col = min(max(int((lon + 180.0) // 0.5), 0), 719)
    if not np.isfinite(result.score[row, col]):
        clat, clon = _cell_centre(row, col)
        return {
            "scored": False,
            "lat": round(clat, 3),
            "lon": round(clon, 3),
            "label": _label_for(clat, clon),
            "values": {key: _round(stack[key][row, col]) for key in CRITERIA},
            "reason": "Not a candidate cell: under 50% land, or a predictor has no data here.",
        }
    entry, explain_id, explain_targets, _ = _explain_context(request, profile, target_id)
    mask = valid_mask(stack)
    finite = np.sort(result.score[mask & np.isfinite(result.score)])
    row_out = _result_row(
        result, None, row * result.score.shape[1] + col, entry, explain_id, explain_targets, finite
    )
    return {"scored": True, **row_out}


@app.get("/api/thumb")
def thumb(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
) -> FileResponse:
    """Cloud-free NASA Blue Marble preview (2 x 2 degrees) of the cell at lat/lon.

    Served from cache/thumbs; fetched from NASA GIBS on a miss unless OFFLINE=1,
    in which case a miss is a 404 and the interface falls back to its own basemap.
    """
    try:
        path = thumbs.thumbnail(lat, lon, offline=offline_mode())
    except FetchError as exc:
        raise HTTPException(status_code=404, detail="no cached preview for this cell") from exc
    clat, clon = thumbs.cell_centre(lat, lon)
    s, w, n, e = thumbs.bbox(clat, clon)
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "public, max-age=86400",
            "X-Bbox": f"{s},{w},{n},{e}",
            "X-Credit": thumbs.CREDIT,
        },
    )


@app.get("/api/tile/{z}/{row}/{col}.jpg")
def tile(z: int, row: int, col: int) -> FileResponse:
    """Detail imagery tile (see src/acquire/tiles.py); 404 when offline and not cached."""
    try:
        path = tiles.tile(z, row, col, offline=offline_mode())
    except tiles.TileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FetchError as exc:
        raise HTTPException(status_code=404, detail="tile not cached") from exc
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=604800"}
    )


@app.get("/api/site3d")
def site3d(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    target_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """Terrain around a site for the God's Eye view, plus local terrain statistics.

    Elevation comes from AWS Terrain Tiles at zoom 10 (~150 m/px at the equator):
    a 1024 x 1024 mosaic around the site. Statistics are computed for the whole
    mosaic and for the 0.5 degree grid cell that was scored.
    """
    STATE.load()   # place names, even when God's Eye is the first thing opened
    return _terrain_payload(lat, lon, target_id, offline_mode())


def _terrain_payload(
    lat: float, lon: float, target_id: str | None, offline: bool
) -> dict[str, Any]:
    """The site3d payload for the scored cell containing (lat, lon)."""
    clat, clon = thumbs.cell_centre(lat, lon)
    try:
        x0, y0 = sitetiles.mosaic_origin(clat, clon)
    except sitetiles.SiteTileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _site3d_payload(clat, clon, target_id, offline, _mosaic_revision(x0, y0))


def _mosaic_revision(x0: int, y0: int) -> tuple:
    """Cache key part that changes whenever a source tile is added or replaced."""
    revision = []
    for j in range(sitetiles.MOSAIC):
        for i in range(sitetiles.MOSAIC):
            path = (
                sitetiles.CACHE
                / "dem"
                / str(sitetiles.DEM_ZOOM)
                / (f"{y0 + j}_{(x0 + i) % (2**sitetiles.DEM_ZOOM)}.png")
            )
            try:
                stat = path.stat()
                revision.append((stat.st_mtime_ns, stat.st_size))
            except FileNotFoundError:
                revision.append(None)
    return tuple(revision)


def _load_mosaic(x0: int, y0: int, offline: bool) -> np.ndarray:
    """The 1024 px God's Eye elevation mosaic, with the API's error messages."""
    try:
        return sitetiles.dem_mosaic(x0, y0, offline=offline)
    except sitetiles.SiteTileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FetchError as exc:
        if offline:
            raise HTTPException(
                status_code=404,
                detail="Terrain for this site is not cached, and the app is in offline mode. "
                "Prefetch it (python -m src.acquire.sitetiles) or copy cache/sitetiles "
                "from a prepared laptop.",
            ) from exc
        raise HTTPException(
            status_code=504,
            detail="Could not download the terrain tiles in time (the network is slow or "
            "blocks s3.amazonaws.com). Run: python -m scripts.check_network",
        ) from exc


@lru_cache(maxsize=4)
def _site_block(x0: int, y0: int, offline: bool, revision: tuple) -> traverse.Block:
    """Decoded elevation mosaic and its per-pixel slope, shared by site3d, the traverse
    and readiness. Errors never enter functools' cache."""
    return traverse.block_from_mosaic(_load_mosaic(x0, y0, offline), x0, y0, sitetiles.DEM_ZOOM)


def cell_coverage(clat: float, clon: float, x0: int, y0: int, z: int, tiles: int) -> float:
    """Share of the scored 0.5 degree cell inside the tile block (top-left tile x0, y0).

    Near the poles a fixed number of Web Mercator tiles spans fewer degrees of latitude,
    so the block can hold only part of the cell. Shares of latitude and longitude extent.
    """
    n = 2**z
    block_north, block_south = terrain.tile_to_lat(y0, z), terrain.tile_to_lat(y0 + tiles, z)
    lat_in = max(0.0, min(clat + 0.25, block_north) - max(clat - 0.25, block_south))
    west_x = terrain.lonlat_to_tile(clat, clon - 0.25, z)[0]
    centre = x0 + tiles / 2
    west_x += round((centre - west_x - n / 1440) / n) * n   # the copy nearest the block
    east_x = west_x + n / 720                                 # 0.5 degree of longitude
    lon_in = max(0.0, min(east_x, x0 + tiles) - max(west_x, x0)) / (east_x - west_x)
    return round(min(1.0, lat_in / 0.5) * min(1.0, lon_in), 4)


@lru_cache(maxsize=8)
def _site3d_payload(
    clat: float, clon: float, target_id: str | None, offline: bool, revision: tuple
) -> dict[str, Any]:
    """Bounded terrain-response cache, keyed by the scored cell's centre."""
    try:
        # Centre the mosaic on the scored cell.
        x0, y0 = sitetiles.mosaic_origin(clat, clon)
    except sitetiles.SiteTileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    block = _site_block(x0, y0, offline, revision)
    dem, slope = block.dem, block.slope
    lat, lon = clat, clon

    z, size = sitetiles.DEM_ZOOM, dem.shape[0]
    px = np.arange(size) + 0.5
    row_lat = np.array([terrain.tile_to_lat(y0 + v / 256.0, z) for v in px])
    col_lon = np.array([terrain.tile_to_lon(x0 + u / 256.0, z) for u in px])

    south, north, west, east = clat - 0.25, clat + 0.25, clon - 0.25, clon + 0.25
    cell = terrain.cell_mask(row_lat, col_lon, south, west, north, east)
    area_stats = terrain.stats(dem, slope)
    cell_stats = terrain.stats(dem, slope, cell) if cell.any() else None
    coverage = cell_coverage(clat, clon, x0, y0, z, sitetiles.MOSAIC)

    def frac(la: float, lo: float, clamp: bool = False) -> list[float]:
        fx, fy = terrain.lonlat_to_tile(la, lo, z)
        u, v = (fx - x0) / sitetiles.MOSAIC, (fy - y0) / sitetiles.MOSAIC
        if clamp:   # the cell outline stays on the block when the block is smaller
            u, v = min(1.0, max(0.0, u)), min(1.0, max(0.0, v))
        return [round(u, 5), round(v, 5)]

    centre_lat = float(row_lat[size // 2])
    metres = float(terrain.pixel_size_m(z, np.array([centre_lat]))[0])
    target_slope = None
    if target_id and target_id in _targets():
        meta = _targets()[target_id]["criteria"].get("slope", {})
        target_slope = {
            "measured_value": meta.get("measured_value", meta.get("value")),
            "baseline": meta.get("baseline"),
            "source_url": meta.get("source_url"),
            "body": _targets()[target_id]["body"],
        }
    img = sitetiles.IMAGERY["s2"]
    factor = 2 ** (img["zoom"] - z)
    display_heights = terrain.block_mean(dem, 4)
    return {
        "lat": lat,
        "lon": lon,
        "label": _label_for(clat, clon),
        "bounds": {
            "north": round(float(terrain.tile_to_lat(y0, z)), 5),
            "south": round(float(terrain.tile_to_lat(y0 + sitetiles.MOSAIC, z)), 5),
            "west": round(float(terrain.tile_to_lon(x0, z)), 5),
            "east": round(float(terrain.tile_to_lon(x0 + sitetiles.MOSAIC, z)), 5),
        },
        "ground_size_m": round(metres * size, 1),
        "pixel_m": round(metres, 2),
        "site": frac(lat, lon),
        "cell": {"nw": frac(north, west, True), "se": frac(south, east, True)},
        "heightmap": {
            "shape": [size // 4, size // 4],
            "encoding": "float32-le-base64",
            "data": _encode(display_heights),
        },
        "display_slopes": {
            "shape": list(display_heights.shape),
            "encoding": "float32-le-base64",
            "data": _encode(terrain.display_slopes(display_heights, round(metres * size, 1))),
        },
        "provenance": {
            "dataset_id": TERRAIN_DATASET_ID,
            "source_url": "https://registry.opendata.aws/terrain-tiles/",
        },
        "stats": {
            "area": area_stats.as_dict(),
            "cell": cell_stats.as_dict() if cell_stats else None,
            "cell_coverage": coverage,
            "slope_baseline_m": round(metres, 1),
            "trafficable_deg": terrain.TRAFFICABLE_DEG,
        },
        "target_slope": target_slope,
        "imagery": {
            "s2": {
                "zoom": img["zoom"],
                "x0": x0 * factor,
                "y0": y0 * factor,
                "tiles": sitetiles.MOSAIC * factor,
                "credit": img["credit"],
                "licence": img["licence"],
            }
        },
        "credits": {"elevation": sitetiles.DEM_CREDIT, "imagery": img["credit"]},
    }


class TraverseWaypoint(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-360.0, le=360.0)
    name: str = Field(default="", max_length=40)


class TraverseRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0, description="the site whose God's Eye block holds the route")
    lon: float = Field(..., ge=-180.0, le=180.0)
    waypoints: list[TraverseWaypoint] = Field(
        ..., min_length=traverse.MIN_WAYPOINTS, max_length=traverse.MAX_WAYPOINTS
    )


@app.post("/api/traverse")
def traverse_route(req: TraverseRequest) -> dict[str, Any]:
    """EVA traverse analysis on the God's Eye elevation block of a site (Feature 5).

    Elevation, terrain slope and grade along each leg at the full ~150 m x cos(latitude)
    pixel spacing, per-leg and total climb, descent and walking time (Tobler), and the
    stretches steeper than the 15 degree rover limit. See src/compute/traverse.py.
    """
    STATE.load()
    clat, clon = thumbs.cell_centre(req.lat, req.lon)
    try:
        x0, y0 = sitetiles.mosaic_origin(clat, clon)
    except sitetiles.SiteTileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    waypoints = [w.model_dump() for w in req.waypoints]
    # Check the geometry first, so a bad route fails fast without touching the tiles.
    size = sitetiles.MOSAIC * traverse.TILE_PX
    probe = traverse.Block(dem=np.zeros((1, 1)), slope=np.zeros((1, 1)), x0=x0, y0=y0, z=sitetiles.DEM_ZOOM)
    for i, w in enumerate(waypoints):
        col, row = probe.to_pixel(w["lat"], w["lon"])
        if not (0.0 <= col <= size and 0.0 <= row <= size):
            raise HTTPException(
                status_code=422,
                detail=f"waypoint {i + 1} ({w['name'] or 'unnamed'}) is outside this site's terrain block",
            )
    block = _site_block(x0, y0, offline_mode(), _mosaic_revision(x0, y0))
    try:
        result = traverse.analyse(block, waypoints)
    except traverse.TraverseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "lat": req.lat,
        "lon": req.lon,
        "label": _label_for(clat, clon),
        **result,
        "provenance": {
            "dataset_id": TERRAIN_DATASET_ID,
            "source_url": "https://registry.opendata.aws/terrain-tiles/",
            "credit": sitetiles.DEM_CREDIT,
        },
    }


@app.get("/api/peek")
def peek_info(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
) -> dict[str, Any]:
    """Relief-shaded Sentinel-2 preview of a cell plus a 64 x 64 heightmap for a 3D card."""
    clat, clon = thumbs.cell_centre(lat, lon)
    if abs(clat) > sitetiles.MAX_SITE_LAT:
        raise HTTPException(status_code=422, detail="no elevation tiles this close to the pole")
    try:
        info = peek.build(clat, clon, offline=offline_mode())
    except FetchError as exc:
        raise HTTPException(status_code=404, detail="preview not cached (offline)") from exc
    return {**info, "image_url": f"/api/peek.jpg?lat={clat}&lon={clon}"}


@app.get("/api/peek.jpg")
def peek_image(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
) -> FileResponse:
    clat, clon = thumbs.cell_centre(lat, lon)
    path = peek.image_path(clat, clon)
    if not path.exists():
        if abs(clat) > sitetiles.MAX_SITE_LAT:
            raise HTTPException(status_code=422, detail="no elevation tiles this close to the pole")
        try:
            peek.build(clat, clon, offline=offline_mode())
        except FetchError as exc:
            raise HTTPException(status_code=404, detail="preview not cached (offline)") from exc
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"}
    )


@app.get("/api/imagery/{source}/{z}/{x}/{y}.jpg")
def imagery(source: str, z: int, x: int, y: int) -> FileResponse:
    """Cached imagery tile for the God's Eye view; 404 when offline and not cached."""
    try:
        path = sitetiles.imagery_tile(source, z, x, y, offline=offline_mode())
    except sitetiles.SiteTileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FetchError as exc:
        raise HTTPException(status_code=404, detail="imagery tile not cached") from exc
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=604800"}
    )


_COORDS = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*$")


@app.get("/api/search")
def search(q: str = Query(..., min_length=1, max_length=80)) -> dict[str, Any]:
    """Find a place: known analogs, named regions, towns, or 'lat, lon'."""
    STATE.load()
    match = _COORDS.match(q)
    if match:
        lat, lon = float(match.group(1)), float(match.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return {
                "results": [
                    {
                        "name": f"{lat:.3f}, {lon:.3f}",
                        "kind": "coordinates",
                        "lat": lat,
                        "lon": lon,
                        "detail": "typed coordinates",
                    }
                ]
            }
        return {"results": []}
    needle = q.strip().lower()
    found: list[tuple[int, float, dict[str, Any]]] = []

    def consider(name: str, kind: str, lat: float, lon: float, detail: str, weight: float) -> None:
        low = name.lower()
        if needle not in low:
            return
        rank = 0 if low.startswith(needle) else 1
        found.append(
            (rank, -weight, {"name": name, "kind": kind, "lat": lat, "lon": lon, "detail": detail})
        )

    for site in _catalog()["sites"]:
        consider(site["name"], "known analog", site["lat"], site["lon"], site["use"], 1e12)
    if STATE.gazetteer is not None:
        for region in STATE.gazetteer.regions:
            consider(region.name, region.kind, region.lat, region.lon, "region", 1e11)
        for place in STATE.gazetteer.places:
            consider(place.name, "place", place.lat, place.lon, place.country, place.population)
    found.sort(key=lambda item: (item[0], item[1], item[2]["name"]))
    seen: set[str] = set()
    results = []
    for _, _, item in found:
        key = f"{item['name']}|{item['kind']}"
        if key not in seen:
            seen.add(key)
            results.append(item)
        if len(results) == 8:
            break
    return {"results": results}


@app.get("/api/scorefield")
def scorefield(
    target_id: str | None = Query(default=None),
    weights: str | None = Query(default=None, description="Comma separated key:weight pairs."),
) -> dict[str, Any]:
    """The whole 360 x 720 score surface, base64 float32, for map rendering."""
    if not target_id:
        target_id = next(iter(_targets()), None)
    request = ScoreRequest(target_id=target_id, weights=_parse_weights(weights))
    result, _, _ = _score(request)
    return _field(result.score)


@app.get("/api/validation")
def validation_report(
    target_id: str = Query(...),
    weights: str | None = Query(default=None, description="Comma separated key:weight pairs."),
) -> dict[str, Any]:
    """Known-analog validation (ROC-AUC and control percentiles) for one target."""
    request = ScoreRequest(target_id=target_id, weights=_parse_weights(weights))
    result, _, _ = _score(request)
    entry = _targets()[target_id]
    return validation.validate(
        result.score, str(entry["body"]), _catalog(), _validation_tag(target_id)
    )


@app.get("/api/analogs")
def analogs() -> dict[str, Any]:
    """The known-analog catalog used for validation and the novelty badge."""
    return _catalog()


@app.get("/api/predictor")
def predictor(key: str) -> dict[str, Any]:
    """One raw predictor grid, base64 float32 (NaN outside candidate land)."""
    stack = STATE.arrays
    if key not in stack:
        raise HTTPException(status_code=404, detail=f"unknown predictor {key!r}")
    return {"key": key, **_field(stack[key])}


# ---------------------------------------------------------------- context layers
# Dust (NASA MERRA-2) and snow/ice months (NASA MODIS) from src/acquire/context_layers.py,
# plus a curated list of analog caves and lava tubes. Shown with a site, never scored.

_CONTEXT: dict[str, Any] = {}


def _context_grids() -> dict[str, np.ndarray] | None:
    path = REPO_ROOT / "cache" / "context.npz"
    if not path.exists():
        return None
    stamp = path.stat().st_mtime
    if _CONTEXT.get("stamp") != stamp:
        with np.load(path) as z:
            grids = {k: z[k] for k in z.files}
        land = np.isfinite(STATE.arrays["vegetation"])
        _CONTEXT.update(stamp=stamp, grids=grids,
                        dust_land=np.sort(grids["dust"][land & np.isfinite(grids["dust"])]))
    return _CONTEXT["grids"]


@lru_cache(maxsize=1)
def _caves() -> list[dict[str, Any]]:
    return json.loads((REPO_ROOT / "data" / "caves.json").read_text(encoding="utf-8"))["sites"]


def _processes(values: dict[str, Any], dust_pct: float | None, snow: float | None) -> list[dict[str, str]]:
    """Plain-language Earth processes at a cell and why they matter for the Moon or Mars."""
    out: list[dict[str, str]] = []
    def num(key: str) -> float | None:
        v = values.get(key)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    if dust_pct is not None and dust_pct >= 85:
        out.append({"icon": "wind", "title": "Dust and wind",
                    "text": f"Dustier air than {dust_pct:.0f}% of Earth's land. Mars has planet-wide dust storms: good for testing seals, solar panels and filters."})
    if snow is not None and snow >= 4:
        out.append({"icon": "snow", "title": "Ice and freeze-thaw",
                    "text": f"Snow or ice in {snow:.0f} of 12 months. Relevant to ice at the Martian poles and lunar cold traps, and to drilling for water."})
    precip, veg = num("precipitation"), num("vegetation")
    if precip is not None and precip < 100 and veg is not None and veg < 0.15:
        out.append({"icon": "drop", "title": "Hyper-arid, almost lifeless",
                    "text": "Very little rain or plant life. Tests how well instruments detect faint signs of life, as rovers must on Mars."})
    mat = num("mean_annual_temperature")
    if mat is not None and mat <= -2:
        out.append({"icon": "snow", "title": "Likely permafrost",
                    "text": f"Mean air temperature {mat:.0f} °C, cold enough for permanently frozen ground. Mars has ground ice under much of its surface."})
    basalt = num("basaltic_volcanic")
    if basalt is not None and basalt >= 0.3:
        out.append({"icon": "volcano", "title": "Volcanic basalt",
                    "text": "Basaltic rock like the lunar maria and the Martian plains: useful for regolith handling, building materials and sampling tools."})
    swing = num("lst_diurnal_range")
    if swing is not None and swing >= 18:
        out.append({"icon": "thermo", "title": "Big day-night swings",
                    "text": f"Ground temperature swings about {swing:.0f} °C between day and night. Stresses materials and batteries the way Mars and Moon nights do."})
    return out


@app.get("/api/context")
def context(lat: float = Query(..., ge=-90.0, le=90.0), lon: float = Query(..., ge=-180.0, le=180.0)) -> dict[str, Any]:
    """Unscored context for a site: dust, snow/ice, Earth processes and nearby caves."""
    row = min(max(int((90.0 - lat) // 0.5), 0), 359)
    col = min(max(int((lon + 180.0) // 0.5), 0), 719)
    values = {key: _round(STATE.arrays[key][row, col]) for key in CRITERIA}
    grids = _context_grids()
    dust = snow = dust_pct = None
    if grids is not None:
        d = float(grids["dust"][row, col])
        if math.isfinite(d):
            dust = round(d, 1)
            ref = _CONTEXT["dust_land"]
            dust_pct = round(100.0 * np.searchsorted(ref, d, side="left") / max(ref.size, 1), 1)
        snow = float(grids["snow_months"][row, col])
    caves = sorted(({**c, "km": round(validation.haversine_km(lat, lon, c["lat"], c["lon"]))} for c in _caves()),
                   key=lambda c: c["km"])
    return {
        "available": grids is not None,
        "dust_ugm3": dust,
        "dust_percentile": dust_pct,
        "snow_months": snow,
        "processes": _processes(values, dust_pct, snow),
        "nearest_caves": caves[:2],
        "not_covered": ["caves and lava tubes are not mapped globally, so they are listed, not scored",
                        "groundwater, permafrost depth and microbial life have no global open dataset here"],
        "sources": [
            {"title": "NASA MERRA-2 dust surface mass concentration, monthly 2023 (via NASA GIBS)",
             "url": "https://gmao.gsfc.nasa.gov/reanalysis/MERRA-2/"},
            {"title": "NASA MODIS Terra monthly snow cover, 2023 (via NASA GIBS)",
             "url": "https://nasa-gibs.github.io/gibs-api-docs/available-visualizations/"},
        ],
    }


@app.get("/api/caves")
def caves() -> dict[str, Any]:
    """Curated analog caves and lava tubes (context only)."""
    return {"sites": _caves()}


@app.get("/api/cell")
def cell(lat: float, lon: float) -> dict[str, Any]:
    """Predictors, label, novelty and provenance for a single coordinate."""
    stack = STATE.arrays
    ranges = _ranges()
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        raise HTTPException(status_code=422, detail="lat/lon out of range")
    row = min(max(int((90.0 - lat) // 0.5), 0), 359)
    col = min(max(int((lon + 180.0) // 0.5), 0), 719)
    clat, clon = _cell_centre(row, col)
    return {
        "row": row,
        "col": col,
        "lat": round(clat, 3),
        "lon": round(clon, 3),
        "label": _label_for(clat, clon),
        "candidate": bool(all(np.isfinite(stack[key][row, col]) for key in CRITERIA)),
        "values": {key: _round(stack[key][row, col]) for key in CRITERIA},
        "lst_source": _lst_source(row, col),
        "novelty": validation.novelty(clat, clon, _catalog()),
        "ranges": {key: {"min": ranges[key].min, "max": ranges[key].max} for key in CRITERIA},
        "sources": SOURCES,
    }


@app.get("/api/qualification")
def qualification_matrix(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    terrain_detail: bool = Query(default=False, alias="terrain"),
) -> dict[str, Any]:
    """Hardware test readiness for the cell containing (lat, lon).

    With ``terrain=1`` the rover requirement uses the share of ground under 15 degrees
    measured on the God's Eye terrain (zoom 10, ~150 m x cos(lat) per pixel) of the scored cell, when that terrain is
    available; otherwise it falls back to the regional slope and says so.
    """
    stack = STATE.arrays
    row = min(max(int((90.0 - lat) // 0.5), 0), 359)
    col = min(max(int((lon + 180.0) // 0.5), 0), 719)
    clat, clon = _cell_centre(row, col)
    values = {key: stack[key][row, col] for key in CRITERIA}
    share, terrain_note = None, "regional slope (0.5 degree cell); open God's Eye for the site terrain"
    if terrain_detail:
        try:
            # Cached tiles only: a readiness panel must never wait on the network.
            stats = _terrain_payload(clat, clon, None, offline=True)["stats"]
            block = stats.get("cell") or stats["area"]
            share = float(block["share_under_15"])
            coverage = stats.get("cell_coverage", 1.0)
            part = "" if coverage >= 0.995 else f", covering {coverage:.0%} of the scored cell"
            terrain_note = (
                f"share of ground under {stats['trafficable_deg']:.0f} degrees on "
                f"{stats['slope_baseline_m']:.0f} m terrain (AWS Terrain Tiles){part}"
            )
        except HTTPException:
            terrain_note = "regional slope: the site terrain is not cached on this machine"
    return {
        "method": qualification.__doc__.strip(),
        "trl_source_url": qualification.TRL_SOURCE_URL,
        "lat": round(clat, 3),
        "lon": round(clon, 3),
        "label": _label_for(clat, clon),
        "scored": bool(all(np.isfinite(values[key]) for key in CRITERIA)),
        "terrain_basis": terrain_note,
        "categories": qualification.assess(values, clat, _ranges(), SOURCES, share_under_15=share),
    }


@app.get("/api/sources")
def sources() -> dict[str, Any]:
    """Dataset ids and URLs behind every number the API returns."""
    ranges = _ranges()
    return {
        "predictors": [
            {"key": key, "label": ranges[key].label, **SOURCES[key]} for key in CRITERIA
        ],
        "datasets": STATE.attrs.get("sources", []),
        "lst_fit": STATE.attrs.get("lst_fit"),
        "basemaps": BASEMAPS,
        "targets": [
            {
                "id": entry["id"],
                "source_url": entry["source_url"],
                "source_label": entry.get("source_label"),
                "criteria": {
                    key: {
                        "dataset_id": value.get("dataset_id"),
                        "source_url": value.get("source_url"),
                        "confidence": value.get("confidence"),
                    }
                    for key, value in entry["criteria"].items()
                },
            }
            for entry in _targets().values()
        ],
        "analogs": {
            "provenance": _catalog().get("provenance"),
            "sites": len(_catalog()["sites"]),
        },
    }


# --------------------------------------------------------------------------
# Digital Image Processing (DIP) Lab endpoints
# --------------------------------------------------------------------------


class DipProcessRequest(BaseModel):
    source_id: str | None = Field(
        default=None,
        description="Built-in offline source id from /api/dip/sources (ignored if image_b64 is given).",
    )
    image_b64: str | None = Field(
        default=None,
        description="Optional base64-encoded PNG/JPEG uploaded by the user.",
    )
    operation: str = Field(description="DIP operation key from /api/dip/operations.")
    params: dict[str, Any] = Field(default_factory=dict)


def _cached_mosaic_roots(kind: str) -> list[tuple[int, int]]:
    """Return sorted (x0, y0) roots of complete 4x4 cached tile mosaics."""
    folder = sitetiles.CACHE / kind / str(sitetiles.DEM_ZOOM)
    if not folder.exists():
        return []
    ext = ".jpg" if kind == "s2" else ".png"
    coords: set[tuple[int, int]] = set()
    for item in folder.glob(f"*{ext}"):
        parts = item.stem.split("_")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            coords.add((int(parts[0]), int(parts[1])))
    roots = [
        (x, y)
        for (y, x) in coords
        if all((y + dy, x + dx) in coords for dx in range(sitetiles.MOSAIC) for dy in range(sitetiles.MOSAIC))
    ]
    return sorted(roots)


def _dip_sources_catalog() -> list[dict[str, Any]]:
    """List all offline-available imagery and raster sources for the DIP Lab."""
    items: list[dict[str, Any]] = []
    gaz = default_gazetteer()

    for x0, y0 in _cached_mosaic_roots("s2"):
        lat = round(terrain.tile_to_lat(y0 + sitetiles.MOSAIC / 2.0, sitetiles.DEM_ZOOM), 2)
        lon = round(terrain.tile_to_lon(x0 + sitetiles.MOSAIC / 2.0, sitetiles.DEM_ZOOM), 2)
        place = gaz.label(lat, lon) or f"{lat:+.2f}°, {lon:+.2f}°"
        items.append(
            {
                "id": f"s2:{x0}:{y0}",
                "group": "Satellite Imagery (Sentinel-2)",
                "label": f"{place} ({lat:+.2f}°, {lon:+.2f}°)",
                "dataset_id": "eox_s2cloudless_2020_z10",
                "source_url": "https://s2maps.eu/",
                "lat": lat,
                "lon": lon,
            }
        )

    for x0, y0 in _cached_mosaic_roots("dem"):
        lat = round(terrain.tile_to_lat(y0 + sitetiles.MOSAIC / 2.0, sitetiles.DEM_ZOOM), 2)
        lon = round(terrain.tile_to_lon(x0 + sitetiles.MOSAIC / 2.0, sitetiles.DEM_ZOOM), 2)
        place = gaz.label(lat, lon) or f"{lat:+.2f}°, {lon:+.2f}°"
        items.append(
            {
                "id": f"dem:{x0}:{y0}",
                "group": "Terrain DEM (Terrarium)",
                "label": f"{place} DEM ({lat:+.2f}°, {lon:+.2f}°)",
                "dataset_id": TERRAIN_DATASET_ID,
                "source_url": "https://registry.opendata.aws/terrain-tiles/",
                "lat": lat,
                "lon": lon,
            }
        )

    for body, filename, label in (
        ("moon", "moon.jpg", "Moon · LRO WAC Global Mosaic"),
        ("mars", "mars.jpg", "Mars · Viking MDIM 2.1 Mosaic"),
        ("earth", "earth.jpg", "Earth · NASA Blue Marble"),
    ):
        if (WEB_PATH / "assets" / filename).exists():
            items.append(
                {
                    "id": f"planet:{body}",
                    "group": "Planetary Mosaics",
                    "label": label,
                    "dataset_id": f"astrava_basemap_{body}",
                    "source_url": BASEMAPS[body]["url"],
                }
            )

    for key, label in (
        ("elevation", "Global Elevation (0.5° DEM)"),
        ("slope", "Global Terrain Slope (°)"),
        ("roughness", "Global Surface Roughness (RMS m)"),
        ("vegetation", "Global MODIS NDVI (Vegetation)"),
        ("lst_diurnal_range", "Global MODIS LST Diurnal Swing (K)"),
        ("precipitation", "Global NASA POWER Precipitation"),
    ):
        src = SOURCES.get(key, {})
        items.append(
            {
                "id": f"predictor:{key}",
                "group": "Global NASA Predictor Rasters",
                "label": label,
                "dataset_id": src.get("dataset_id", key),
                "source_url": src.get("source_url", "https://power.larc.nasa.gov/"),
            }
        )

    return items


def _load_dip_source(source_id: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an offline RGB uint8 image array and its provenance metadata."""
    catalog = {item["id"]: item for item in _dip_sources_catalog()}
    if source_id not in catalog:
        raise HTTPException(status_code=404, detail=f"unknown DIP source {source_id!r}")
    meta = catalog[source_id]

    if source_id.startswith("s2:"):
        _, sx, sy = source_id.split(":")
        x0, y0 = int(sx), int(sy)
        folder = sitetiles.CACHE / "s2" / str(sitetiles.DEM_ZOOM)
        rows = []
        for dy in range(sitetiles.MOSAIC):
            row_tiles = []
            for dx in range(sitetiles.MOSAIC):
                tile_path = folder / f"{y0 + dy}_{x0 + dx}.jpg"
                with Image.open(tile_path) as im:
                    row_tiles.append(np.asarray(im.convert("RGB")))
            rows.append(np.hstack(row_tiles))
        return np.vstack(rows), meta

    if source_id.startswith("dem:"):
        _, sx, sy = source_id.split(":")
        x0, y0 = int(sx), int(sy)
        dem = sitetiles.dem_mosaic(x0, y0, offline=True)
        return dip.raster_to_grayscale_rgb(dem), meta

    if source_id.startswith("planet:"):
        body = source_id.split(":", 1)[1]
        asset = WEB_PATH / "assets" / f"{body}.jpg"
        with Image.open(asset) as im:
            return np.asarray(im.convert("RGB")), meta

    if source_id.startswith("predictor:"):
        key = source_id.split(":", 1)[1]
        STATE.load()
        assert STATE.stack is not None
        grid = np.asarray(STATE.stack[key], dtype=np.float64)
        return dip.raster_to_grayscale_rgb(grid), meta

    raise HTTPException(status_code=404, detail=f"unsupported DIP source {source_id!r}")


@app.get("/api/dip/sources")
def dip_sources() -> dict[str, Any]:
    """List offline imagery and raster sources available in the DIP Lab."""
    return {"sources": _dip_sources_catalog()}


@app.get("/api/dip/operations")
def dip_operations() -> dict[str, Any]:
    """List all deterministic DIP operations, parameter schemas, and formulas."""
    return {
        "categories": dip.CATEGORIES,
        "operations": [
            {"id": op_id, **spec} for op_id, spec in dip.OPERATIONS.items()
        ],
    }


@app.post("/api/dip/process")
def dip_process(req: DipProcessRequest) -> dict[str, Any]:
    """Run a deterministic Digital Image Processing task and return images, histograms, and metrics."""
    if req.operation not in dip.OPERATIONS:
        raise HTTPException(status_code=422, detail=f"unknown DIP operation {req.operation!r}")

    if req.image_b64:
        try:
            rgb = dip.decode_uploaded_image(req.image_b64)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"invalid uploaded image: {exc}") from exc
        source_meta = {
            "id": "upload",
            "label": "User-uploaded image",
            "dataset_id": "user_upload",
            "source_url": "local://upload",
        }
    else:
        if not req.source_id:
            sources = _dip_sources_catalog()
            if not sources:
                raise HTTPException(status_code=404, detail="no offline DIP sources available")
            source_id = sources[0]["id"]
        else:
            source_id = req.source_id
        rgb, source_meta = _load_dip_source(source_id)

    try:
        result = dip.apply_operation(rgb, req.operation, req.params)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result["source"] = source_meta
    return result


# --------------------------------------------------------------------------
# Integrated Planetary & Earth Image Similarity Endpoints
# --------------------------------------------------------------------------


class ImageFeaturesRequest(BaseModel):
    target_id: str | None = Field(default=None, description="Planetary target id from data/targets.json.")
    lat: float | None = Field(default=None, ge=-90.0, le=90.0, description="Earth latitude.")
    lon: float | None = Field(default=None, ge=-180.0, le=180.0, description="Earth longitude.")
    image_tier: str = Field(default="auto", description="'auto', 'high_res_only', or 'global_hd'.")
    image_b64: str | None = Field(default=None, description="Optional uploaded base64 PNG/JPEG.")
    operation: str | None = Field(default=None, description="Optional DIP operation applied before feature extraction.")
    params: dict[str, Any] = Field(default_factory=dict)


class ImageSimilarityRequest(BaseModel):
    target_id: str = Field(description="Planetary reference target id (Moon or Mars).")
    lat: float = Field(ge=-90.0, le=90.0, description="Earth candidate latitude.")
    lon: float = Field(ge=-180.0, le=180.0, description="Earth candidate longitude.")
    image_tier: str = Field(default="auto")
    operation: str | None = Field(default=None)
    params: dict[str, Any] = Field(default_factory=dict)
    image_weights: dict[str, float] | None = Field(default=None)


class PlanetaryCompareRequest(BaseModel):
    target_id: str = Field(description="Planetary reference target id (Moon or Mars).")
    lat: float = Field(ge=-90.0, le=90.0, description="Earth candidate latitude.")
    lon: float = Field(ge=-180.0, le=180.0, description="Earth candidate longitude.")
    operation: str = Field(default="contrast_stretch", description="DIP operation from /api/dip/operations or 'none'.")
    params: dict[str, Any] = Field(default_factory=dict)
    scoring_mode: str = Field(default="integrated")
    alpha: float | None = Field(default=None)
    beta: float | None = Field(default=None)
    image_tier: str = Field(default="auto")
    missing_modality: str = Field(default="unavailable")
    image_weights: dict[str, float] | None = Field(default=None)


class PlanetaryEvaluateRequest(BaseModel):
    target_id: str = Field(default="lunar_south_pole")
    alpha: float = Field(default=feature_fusion.DEFAULT_ALPHA, ge=0.0, le=1.0)
    beta: float = Field(default=feature_fusion.DEFAULT_BETA, ge=0.0, le=1.0)
    image_tier: str = Field(default="auto")


def _binary_classification_metrics(
    positives: list[float], negatives: list[float]
) -> dict[str, float | int | None]:
    """Deterministic ROC-AUC, Average Precision, Precision, Recall (at median threshold)."""
    if not positives or not negatives:
        return {"roc_auc": None, "average_precision": None, "precision": None, "recall": None, "n_pos": len(positives), "n_neg": len(negatives)}
    # Mann-Whitney U exact ROC-AUC
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    auc = wins / (len(positives) * len(negatives))

    labeled = [(v, 1) for v in positives] + [(v, 0) for v in negatives]
    labeled.sort(key=lambda x: -x[0])
    tp = 0
    precisions: list[float] = []
    for rank, (_, y) in enumerate(labeled, start=1):
        if y == 1:
            tp += 1
            precisions.append(tp / rank)
    ap = float(np.mean(precisions)) if precisions else 0.0

    # Threshold at midpoint of positive and negative medians for interpretable P/R
    thresh = 0.5 * (float(np.median(positives)) + float(np.median(negatives)))
    tp_t = sum(1 for p in positives if p >= thresh)
    fp_t = sum(1 for n in negatives if n >= thresh)
    precision = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0.0
    recall = tp_t / len(positives)
    return {
        "roc_auc": round(auc, 4),
        "average_precision": round(ap, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "threshold_used": round(thresh, 4),
        "n_pos": len(positives),
        "n_neg": len(negatives),
    }


@app.post("/api/image/features")
def api_image_features(req: ImageFeaturesRequest) -> dict[str, Any]:
    """Extract deterministic texture, edge, morphology, frequency, and histogram features."""
    if req.image_b64:
        try:
            rgb = dip.decode_uploaded_image(req.image_b64)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"invalid image_b64: {exc}") from exc
        meta = {
            "source_key": "upload",
            "dataset_id": "user_upload",
            "source_url": "local://upload",
            "sensor": "User uploaded image",
            "image_tier": "upload",
        }
        feats = image_features.extract_image_features(
            rgb, preprocess_op=req.operation, preprocess_params=req.params
        )
        return {"metadata": meta, "features": feats, "cache": image_features.feature_cache_stats()}

    if req.target_id:
        targets = _targets()
        if req.target_id not in targets:
            raise HTTPException(status_code=404, detail=f"unknown target {req.target_id!r}")
        t = targets[req.target_id]
        try:
            rgb, meta = image_features.load_planetary_patch(
                t["body"], float(t["latitude"]), float(t["longitude"])
            )
            feats = image_features.cached_extract_features(
                rgb, meta["dataset_id"], meta["source_key"], req.operation, req.params
            )
        except image_features.ImageFeatureError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"metadata": meta, "features": feats, "cache": image_features.feature_cache_stats()}

    if req.lat is not None and req.lon is not None:
        try:
            rgb, meta = image_features.load_earth_patch(req.lat, req.lon, image_tier=req.image_tier)
        except image_features.ImageFeatureError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if rgb is None:
            return {"metadata": meta, "features": None, "available": False}
        feats = image_features.cached_extract_features(
            rgb, meta["dataset_id"], meta["source_key"], req.operation, req.params
        )
        return {"metadata": meta, "features": feats, "available": True, "cache": image_features.feature_cache_stats()}

    raise HTTPException(status_code=422, detail="provide target_id, (lat, lon), or image_b64")


@app.post("/api/image/similarity")
def api_image_similarity(req: ImageSimilarityRequest) -> dict[str, Any]:
    """Compute feature-based Image Processing Similarity S_i between a Moon/Mars target and Earth."""
    targets = _targets()
    if req.target_id not in targets:
        raise HTTPException(status_code=404, detail=f"unknown target {req.target_id!r}")
    t = targets[req.target_id]
    try:
        ref_rgb, ref_meta = image_features.load_planetary_patch(
            t["body"], float(t["latitude"]), float(t["longitude"])
        )
        earth_rgb, earth_meta = image_features.load_earth_patch(
            req.lat, req.lon, image_tier=req.image_tier
        )
    except image_features.ImageFeatureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if earth_rgb is None:
        return {
            "available": False,
            "image_similarity": None,
            "planetary_reference": ref_meta,
            "earth_candidate": earth_meta,
            "policy_note": "Earth image unavailable under requested image_tier; never substituted with 0.",
        }

    ref_feats = image_features.cached_extract_features(
        ref_rgb, ref_meta["dataset_id"], ref_meta["source_key"], req.operation, req.params
    )
    cand_feats = image_features.cached_extract_features(
        earth_rgb, earth_meta["dataset_id"], earth_meta["source_key"], req.operation, req.params
    )
    try:
        sim = image_similarity.compute_image_similarity(
            ref_feats, cand_feats, weights=req.image_weights, ref_rgb=ref_rgb, cand_rgb=earth_rgb
        )
    except image_similarity.ImageSimilarityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "available": True,
        **sim,
        "planetary_reference": ref_meta,
        "earth_candidate": earth_meta,
        "reference_features": ref_feats,
        "candidate_features": cand_feats,
    }


@app.post("/api/planetary/compare")
def api_planetary_compare(req: PlanetaryCompareRequest) -> dict[str, Any]:
    """Full side-by-side Planetary vs Earth comparison: Original & Processed images, Se, Si, Sc."""
    targets = _targets()
    if req.target_id not in targets:
        raise HTTPException(status_code=404, detail=f"unknown target {req.target_id!r}")
    t = targets[req.target_id]

    try:
        alpha, beta = feature_fusion.resolve_weights(
            req.scoring_mode, alpha=req.alpha, beta=req.beta
        )
    except feature_fusion.FusionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # 1. Environmental Similarity (Engine One — preserved untouched)
    env_req = ScoreRequest(target_id=req.target_id)
    env_result, profile, target_id = _score(env_req)
    stack = STATE.arrays
    row_i = max(0, min(env_result.score.shape[0] - 1, math.floor((90.0 - req.lat) * 2.0)))
    col_i = max(0, min(env_result.score.shape[1] - 1, math.floor((req.lon + 180.0) * 2.0)))
    se_raw = float(env_result.score[row_i, col_i])
    se_val: float | None = se_raw if math.isfinite(se_raw) else None
    mask = valid_mask(stack)
    finite_scores = np.sort(env_result.score[mask & np.isfinite(env_result.score)])
    env_percentile = (
        round(float(np.searchsorted(finite_scores, se_raw) / max(1, finite_scores.size) * 100.0), 2)
        if se_val is not None
        else None
    )

    env_criteria = []
    ranges = _ranges()
    for key in CRITERIA:
        val = float(stack[key][row_i, col_i])
        sim_k = float(env_result.similarities[key][row_i, col_i])
        env_criteria.append(
            {
                "key": key,
                "label": ranges[key].label,
                "unit": ranges[key].unit,
                "earth_value": round(val, 4) if math.isfinite(val) else None,
                "target_value": _optional(profile.get(key)),
                "effective_target": _optional(env_result.effective_target.get(key)),
                "similarity": round(sim_k, 4) if math.isfinite(sim_k) else None,
                "weight": round(float(env_result.weights[key]), 4),
                "dataset_id": SOURCES[key]["dataset_id"],
                "source_url": SOURCES[key]["source_url"],
            }
        )

    # 2. Load Planetary & Earth images and apply the selected DIP operation to both
    try:
        ref_rgb, ref_meta = image_features.load_planetary_patch(
            t["body"], float(t["latitude"]), float(t["longitude"])
        )
        earth_rgb, earth_meta = image_features.load_earth_patch(
            req.lat, req.lon, image_tier=req.image_tier
        )
    except image_features.ImageFeatureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    op_key = None if req.operation in (None, "", "none") else req.operation
    if op_key is not None and op_key not in dip.OPERATIONS:
        raise HTTPException(status_code=422, detail=f"unknown DIP operation {op_key!r}")

    ref_orig, ref_proc, _ref_mask, ref_prep = image_features.validate_and_preprocess(
        ref_rgb, preprocess_op=op_key, preprocess_params=req.params, normalize_contrast=(op_key is None)
    )
    # Extract canonical baseline features so S_i and S_c always match /api/score & the Ranked Table
    ref_feats = image_features.cached_extract_features(
        ref_rgb, ref_meta["dataset_id"], ref_meta["source_key"]
    )
    ref_gray = dip.to_grayscale(ref_proc)
    ref_panel = {
        "metadata": {**ref_meta, "preprocessing": ref_prep},
        "original_png_b64": dip.encode_png_b64(ref_orig),
        "processed_png_b64": dip.encode_png_b64(ref_proc),
        "edge_png_b64": dip.encode_png_b64(dip.canny_edges(ref_gray)),
        "texture_lbp_png_b64": dip.encode_png_b64(texture_analysis.compute_lbp_map(ref_gray)),
        "fft_png_b64": dip.encode_png_b64(frequency_analysis.fft_log_spectrum_uint8(ref_gray)),
        "features": ref_feats,
    }

    earth_panel: dict[str, Any]
    img_sim_out: dict[str, Any] | None = None
    si_val: float | None = None
    diff_png_b64: str | None = None

    if earth_rgb is not None:
        e_orig, e_proc, _e_mask, e_prep = image_features.validate_and_preprocess(
            earth_rgb, preprocess_op=op_key, preprocess_params=req.params, normalize_contrast=(op_key is None)
        )
        cand_feats = image_features.cached_extract_features(
            earth_rgb, earth_meta["dataset_id"], earth_meta["source_key"]
        )
        try:
            img_sim_out = image_similarity.compute_image_similarity(
                ref_feats, cand_feats, weights=req.image_weights, ref_rgb=ref_proc, cand_rgb=e_proc
            )
        except image_similarity.ImageSimilarityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        si_val = float(img_sim_out["image_similarity"])
        e_gray = dip.to_grayscale(e_proc)
        # Difference visualization (explicitly flagged as non-co-registered cross-planet)
        diff_abs = np.abs(ref_gray - e_gray)
        diff_u8 = np.clip(np.rint(diff_abs), 0, 255).astype(np.uint8)
        diff_png_b64 = dip.encode_png_b64(dip.THERMAL_LUT[diff_u8])
        earth_panel = {
            "available": True,
            "metadata": {**earth_meta, "preprocessing": e_prep},
            "original_png_b64": dip.encode_png_b64(e_orig),
            "processed_png_b64": dip.encode_png_b64(e_proc),
            "edge_png_b64": dip.encode_png_b64(dip.canny_edges(e_gray)),
            "texture_lbp_png_b64": dip.encode_png_b64(texture_analysis.compute_lbp_map(e_gray)),
            "fft_png_b64": dip.encode_png_b64(frequency_analysis.fft_log_spectrum_uint8(e_gray)),
            "features": cand_feats,
        }
    else:
        earth_panel = {"available": False, "metadata": earth_meta}

    # 3. Integrated Similarity Fusion (Engine Three)
    fused = feature_fusion.fuse_scores(
        se=se_val,
        si=si_val,
        scoring_mode=req.scoring_mode,
        alpha=alpha,
        beta=beta,
        missing_modality=req.missing_modality,
    )

    place_label = _label_for(req.lat, req.lon)
    return {
        "target": {
            "id": target_id,
            "name": t["name"],
            "short_name": t["short_name"],
            "body": t["body"],
            "latitude": t["latitude"],
            "longitude": t["longitude"],
            "source_url": t["source_url"],
        },
        "earth_location": {
            "lat": round(req.lat, 4),
            "lon": round(req.lon, 4),
            "label": place_label,
        },
        "operation": {
            "id": op_key or "none",
            "name": dip.OPERATIONS[op_key]["name"] if op_key else "Contrast Stretch (Default)",
            "formula": dip.OPERATIONS[op_key]["formula"] if op_key else "Percentile [2%, 98%] normalization",
            "params": req.params,
        },
        "environmental": {
            "score": fused["environmental_score"],
            "percentile": env_percentile,
            "criteria": env_criteria,
        },
        "image_similarity": img_sim_out,
        "fusion": fused,
        "planetary_panel": ref_panel,
        "earth_panel": earth_panel,
        "difference_map": {
            "png_b64": diff_png_b64,
            "spatial_alignment_valid": False,
            "note": (
                "Visual intensity difference map shown for qualitative inspection only; "
                "planetary and Earth images are not spatially co-registered."
            ),
        },
    }


@app.post("/api/planetary/evaluate")
def api_planetary_evaluate(req: PlanetaryEvaluateRequest) -> dict[str, Any]:
    """Reproducible scientific evaluation: Environmental vs Image vs Integrated on known analogs."""
    targets = _targets()
    if req.target_id not in targets:
        raise HTTPException(status_code=404, detail=f"unknown target {req.target_id!r}")
    try:
        alpha, beta = feature_fusion.resolve_weights("integrated", alpha=req.alpha, beta=req.beta)
    except feature_fusion.FusionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    t = targets[req.target_id]
    body = str(t["body"])
    tag = t.get("validation_tag")
    env_result, _, _ = _score(ScoreRequest(target_id=req.target_id))

    ref_rgb, ref_meta = image_features.load_planetary_patch(
        body, float(t["latitude"]), float(t["longitude"])
    )
    ref_feats = image_features.cached_extract_features(
        ref_rgb, ref_meta["dataset_id"], ref_meta["source_key"]
    )

    cat = _catalog()
    rows: list[dict[str, Any]] = []
    pos_se, neg_se = [], []
    pos_si, neg_si = [], []
    pos_sc, neg_sc = [], []
    ablation_scores: dict[str, tuple[list[float], list[float]]] = {
        g: ([], []) for g in image_similarity.FEATURE_GROUPS
    }

    def _eval_site(site: dict[str, Any], is_pos: bool) -> None:
        lat_s, lon_s = float(site["lat"]), float(site["lon"])
        r_i = max(0, min(env_result.score.shape[0] - 1, math.floor((90.0 - lat_s) * 2.0)))
        c_i = max(0, min(env_result.score.shape[1] - 1, math.floor((lon_s + 180.0) * 2.0)))
        se_v = float(env_result.score[r_i, c_i])
        if not math.isfinite(se_v):
            return
        e_rgb, e_meta = image_features.load_earth_patch(lat_s, lon_s, image_tier=req.image_tier)
        si_v: float | None = None
        comps: dict[str, float] | None = None
        if e_rgb is not None:
            c_feats = image_features.cached_extract_features(
                e_rgb, e_meta["dataset_id"], e_meta["source_key"]
            )
            sim_full = image_similarity.compute_image_similarity(ref_feats, c_feats)
            si_v = float(sim_full["image_similarity"])
            comps = sim_full["components"]
            for dropped in image_similarity.FEATURE_GROUPS:
                w_ab = {g: (0.0 if g == dropped else image_similarity.DEFAULT_IMAGE_WEIGHTS[g]) for g in image_similarity.FEATURE_GROUPS}
                si_ab = image_similarity.compute_image_similarity(ref_feats, c_feats, weights=w_ab)["image_similarity"]
                sc_ab = alpha * se_v + beta * si_ab
                (ablation_scores[dropped][0] if is_pos else ablation_scores[dropped][1]).append(sc_ab)

        fused = feature_fusion.fuse_scores(se_v, si_v, "integrated", alpha=alpha, beta=beta)
        sc_v = fused["integrated_score"]
        (pos_se if is_pos else neg_se).append(se_v)
        if si_v is not None:
            (pos_si if is_pos else neg_si).append(si_v)
        if sc_v is not None:
            (pos_sc if is_pos else neg_sc).append(sc_v)
        rows.append(
            {
                "id": site["name"],
                "role": "positive" if is_pos else "negative_control",
                "lat": lat_s,
                "lon": lon_s,
                "se": round(se_v, 4),
                "si": round(si_v, 4) if si_v is not None else None,
                "sc": round(sc_v, 4) if sc_v is not None else None,
                "image_tier": e_meta.get("image_tier"),
                "components": comps,
            }
        )

    for site in cat["sites"]:
        bodies = [b.lower() for b in site.get("bodies", [])]
        tags = site.get("tags", [])
        if body.lower() in bodies and (not tag or not tags or tag in tags):
            _eval_site(site, True)
    for neg in cat.get("negatives", []):
        _eval_site(neg, False)

    ablation_report = {
        dropped: _binary_classification_metrics(p_list, n_list)["roc_auc"]
        for dropped, (p_list, n_list) in ablation_scores.items()
    }

    return {
        "target_id": req.target_id,
        "body": body,
        "weights": {"alpha": alpha, "beta": beta},
        "image_tier": req.image_tier,
        "models": {
            "environmental_only": _binary_classification_metrics(pos_se, neg_se),
            "image_only": _binary_classification_metrics(pos_si, neg_si),
            "integrated": _binary_classification_metrics(pos_sc, neg_sc),
        },
        "weight_sensitivity": feature_fusion.weight_sensitivity(rows, top_k=5),
        "feature_ablation_roc_auc": ablation_report,
        "sites": rows,
        "limitations": [
            "Cross-planet imagery differs in sensor modality, spatial resolution, solar illumination angle, and projection.",
            "Higher similarity scores indicate proxy resemblance of measured features, not geological equivalence or base suitability.",
            "High-resolution Sentinel-2 tiles are cached offline for 7 sites; remaining cells use Blue Marble HD/thumbnails under 'auto'.",
        ],
    }


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _optional(value: Any) -> float | None:
    """A finite float, or None for 'not used'."""
    if value is None:
        return None
    number = float(value)
    return round(number, 4) if math.isfinite(number) else None


def _validation_tag(target_id: str | None) -> str | None:
    return _targets()[target_id].get("validation_tag") if target_id else None


def _round(value: Any) -> float | None:
    number = float(value)
    return round(number, 4) if math.isfinite(number) else None


def _parse_weights(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    parsed: dict[str, float] = {}
    for pair in raw.split(","):
        if not pair.strip():
            continue
        if ":" not in pair:
            raise HTTPException(status_code=422, detail=f"bad weight {pair!r}")
        key, value = pair.split(":", 1)
        try:
            parsed[key.strip()] = float(value)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"bad weight {pair!r}") from exc
    return parsed


class _RevalidatingStaticFiles(StaticFiles):
    """Static files the browser must re-check on every load.

    Without a Cache-Control header browsers guess a freshness lifetime and can keep
    running an old app.js or globe.js after the code changes. "no-cache" still lets
    them reuse their copy, but only after a cheap ETag check (304 Not Modified).
    """

    async def get_response(self, path: str, scope):  # type: ignore[no-untyped-def]
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


if WEB_PATH.exists():
    # Use JavaScript MIME types regardless of the host's file associations.
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/javascript", ".mjs")
    app.mount("/", _RevalidatingStaticFiles(directory=str(WEB_PATH), html=True), name="web")
