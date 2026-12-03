"""Integrated Environmental + Image Processing Similarity Fusion (Engine Three).

Combines:
  - Engine One: Environmental Similarity S_e in [0, 1]
  - Engine Two: Image Processing Similarity S_i in [0, 1]

Mathematical formulation:
    S_c = alpha * S_e + beta * S_i,   subject to alpha + beta = 1, alpha, beta in [0, 1]

Initial experimental configuration:
    alpha = 0.60, beta = 0.40  (configurable; NOT claimed to be scientifically optimal).

Strict missing-modality discipline:
  - Missing or invalid image similarity NEVER silently becomes S_i = 0.0.
  - Under policy ``"unavailable"`` (default), S_c is returned as ``None`` with
    ``integrated_available = False``.
  - Under policy ``"fallback_environmental"``, S_c explicitly falls back to S_e
    with ``fallback_applied = True`` and an explanatory note.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import spearmanr

DEFAULT_ALPHA = 0.60
DEFAULT_BETA = 0.40
SCORING_MODES: tuple[str, ...] = ("environmental", "image", "integrated")
MISSING_POLICIES: tuple[str, ...] = ("unavailable", "fallback_environmental")


class FusionError(ValueError):
    """Raised when fusion weights, scores, or modes are invalid."""


def resolve_weights(
    scoring_mode: str = "integrated",
    alpha: float | None = None,
    beta: float | None = None,
) -> tuple[float, float]:
    """Validate and resolve (alpha, beta) for the requested scoring mode."""
    if scoring_mode not in SCORING_MODES:
        raise FusionError(f"unknown scoring_mode {scoring_mode!r}; expected one of {SCORING_MODES}")

    if scoring_mode == "environmental":
        return 1.0, 0.0
    if scoring_mode == "image":
        return 0.0, 1.0

    # Integrated mode
    if alpha is None and beta is None:
        a, b = DEFAULT_ALPHA, DEFAULT_BETA
    elif alpha is not None and beta is None:
        a = float(alpha)
        b = round(1.0 - a, 10)
    elif alpha is None and beta is not None:
        b = float(beta)
        a = round(1.0 - b, 10)
    else:
        a = float(alpha)
        b = float(beta)

    if not (math.isfinite(a) and math.isfinite(b)):
        raise FusionError(f"alpha and beta must be finite, got alpha={a}, beta={b}")
    if a < 0.0 or a > 1.0 or b < 0.0 or b > 1.0:
        raise FusionError(f"alpha and beta must be in [0, 1], got alpha={a}, beta={b}")
    if abs((a + b) - 1.0) > 1e-6:
        raise FusionError(f"alpha + beta must equal 1.0, got {a} + {b} = {a + b:.6f}")
    return round(a, 6), round(b, 6)


def fuse_scores(
    se: float | None,
    si: float | None,
    scoring_mode: str = "integrated",
    alpha: float | None = None,
    beta: float | None = None,
    missing_modality: str = "unavailable",
) -> dict[str, Any]:
    """Compute integrated similarity S_c and return all three scores separately."""
    if missing_modality not in MISSING_POLICIES:
        raise FusionError(f"unknown missing_modality policy {missing_modality!r}")

    a, b = resolve_weights(scoring_mode, alpha=alpha, beta=beta)

    se_ok = se is not None and math.isfinite(float(se))
    si_ok = si is not None and math.isfinite(float(si))
    se_val = round(float(np.clip(float(se), 0.0, 1.0)), 6) if se_ok else None
    si_val = round(float(np.clip(float(si), 0.0, 1.0)), 6) if si_ok else None

    sc_val: float | None = None
    available = False
    fallback_applied = False
    policy_note: str | None = None

    if scoring_mode == "environmental":
        if se_val is not None:
            sc_val = se_val
            available = True
        else:
            policy_note = "Environmental similarity unavailable."
    elif scoring_mode == "image":
        if si_val is not None:
            sc_val = si_val
            available = True
        else:
            policy_note = "Image similarity unavailable for this location."
    else:
        # Integrated mode: S_c = alpha * S_e + beta * S_i
        if se_val is not None and si_val is not None:
            sc_val = round(float(np.clip(a * se_val + b * si_val, 0.0, 1.0)), 6)
            available = True
        elif se_val is not None and si_val is None:
            if missing_modality == "fallback_environmental":
                sc_val = se_val
                available = True
                fallback_applied = True
                policy_note = (
                    "Image similarity unavailable; applied explicit 'fallback_environmental' "
                    "policy (returned S_e without substituting S_i = 0)."
                )
            else:
                sc_val = None
                available = False
                policy_note = (
                    "Image similarity unavailable; integrated score marked unavailable "
                    "(never silently substituted with S_i = 0)."
                )
        else:
            sc_val = None
            available = False
            policy_note = "Environmental similarity unavailable."

    env_contrib = round(a * se_val, 6) if (se_val is not None and available and not fallback_applied) else None
    img_contrib = round(b * si_val, 6) if (si_val is not None and available and not fallback_applied) else None

    return {
        "scoring_mode": scoring_mode,
        "environmental_score": se_val,
        "image_score": si_val,
        "integrated_score": sc_val,
        "alpha": a,
        "beta": b,
        "environmental_contribution": env_contrib,
        "image_contribution": img_contrib,
        "available": available,
        "fallback_applied": fallback_applied,
        "missing_modality_policy": missing_modality,
        "policy_note": policy_note,
    }


def weight_sensitivity(
    items: list[dict[str, Any]],
    alphas: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0),
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Run weight sensitivity sweep across (alpha, 1-alpha) for a list of scored candidates.

    Each item in ``items`` must carry ``id``, ``se`` (float), and ``si`` (float).
    Compares each weighting against the environmental-only baseline (alpha = 1.0).
    """
    valid = [x for x in items if x.get("se") is not None and x.get("si") is not None]
    if len(valid) < 2:
        return []

    se_arr = np.array([float(x["se"]) for x in valid], dtype=np.float64)
    si_arr = np.array([float(x["si"]) for x in valid], dtype=np.float64)
    ids = [x["id"] for x in valid]

    base_order = np.argsort(-se_arr, kind="stable")
    base_top = {ids[i] for i in base_order[:top_k]}

    report: list[dict[str, Any]] = []
    for a in alphas:
        b = round(1.0 - a, 4)
        sc = a * se_arr + b * si_arr
        order = np.argsort(-sc, kind="stable")
        cur_top = {ids[i] for i in order[:top_k]}
        overlap = len(base_top & cur_top) / max(1, min(top_k, len(valid)))
        rho, _ = spearmanr(se_arr, sc)
        rho_val = 1.0 if not math.isfinite(float(rho)) else round(float(rho), 4)
        report.append(
            {
                "alpha": round(a, 2),
                "beta": round(b, 2),
                "spearman_vs_env": rho_val,
                "top_k_overlap_vs_env": round(overlap, 4),
                "top_candidate_id": ids[int(order[0])],
                "top_score": round(float(sc[int(order[0])]), 4),
            }
        )
    return report
