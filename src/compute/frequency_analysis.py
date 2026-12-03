"""Deterministic 2D Frequency Domain (FFT) feature extraction for terrain imagery.

Pure NumPy implementation computing:
- 2D Discrete Fourier Transform power spectrum (DC-centered via fftshift).
- Low-frequency, mid-frequency, and high-frequency energy fractions.
- 16-bin normalized radial frequency energy profile (rotation-invariant).
- Spectral entropy (information spread across spatial frequencies).
- Visualization helper for the 2D FFT log magnitude spectrum.
"""

from __future__ import annotations

from typing import Any

import numpy as np

RADIAL_BINS = 16


def analyze_frequency(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    radial_bins: int = RADIAL_BINS,
) -> dict[str, Any]:
    """Extract rotation-invariant 2D FFT frequency descriptors."""
    h, w = gray.shape
    valid = np.isfinite(gray) if mask is None else (np.isfinite(gray) & mask.astype(bool))
    if not np.any(valid) or h < 4 or w < 4:
        return {
            "low_freq_energy": 0.0,
            "mid_freq_energy": 0.0,
            "high_freq_energy": 0.0,
            "spectral_entropy": 0.0,
            "radial_profile": [0.0] * radial_bins,
        }

    mean_val = float(np.mean(gray[valid]))
    # Zero-mean input with Hann window reduces border leakage artifacts
    centered = np.where(valid, gray.astype(np.float64) - mean_val, 0.0)
    win_y = np.hanning(h)[:, None]
    win_x = np.hanning(w)[None, :]
    windowed = centered * (win_y * win_x)

    f_shift = np.fft.fftshift(np.fft.fft2(windowed))
    power = np.abs(f_shift) ** 2

    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(yy - cy, xx - cx)
    r_max = max(1.0, min(cy, cx))
    r_norm = dist / r_max

    # Exclude exact DC bin (already zero-meaned) and corners outside inscribed circle
    in_disk = (r_norm > 0.0) & (r_norm <= 1.0)
    total_power = float(power[in_disk].sum())
    if total_power <= 1e-12:
        return {
            "low_freq_energy": 0.0,
            "mid_freq_energy": 0.0,
            "high_freq_energy": 0.0,
            "spectral_entropy": 0.0,
            "radial_profile": [0.0] * radial_bins,
        }

    low_energy = float(power[in_disk & (r_norm <= 0.15)].sum()) / total_power
    mid_energy = float(power[in_disk & (r_norm > 0.15) & (r_norm <= 0.45)].sum()) / total_power
    high_energy = float(power[in_disk & (r_norm > 0.45)].sum()) / total_power

    # 16 concentric radial frequency bands (rotation-invariant)
    edges = np.linspace(0.0, 1.0, radial_bins + 1)
    radial: list[float] = []
    for i in range(radial_bins):
        band = in_disk & (r_norm >= edges[i]) & (r_norm < edges[i + 1] if i < radial_bins - 1 else r_norm <= edges[i + 1])
        radial.append(round(float(power[band].sum()) / total_power, 6))

    # Normalized spectral entropy over radial profile in [0, 1]
    p_arr = np.asarray(radial, dtype=np.float64)
    p_sum = p_arr.sum()
    if p_sum > 0:
        p_norm = p_arr / p_sum
        nz = p_norm[p_norm > 0]
        ent = float(-np.sum(nz * np.log2(nz))) / np.log2(radial_bins)
    else:
        ent = 0.0

    return {
        "low_freq_energy": round(low_energy, 6),
        "mid_freq_energy": round(mid_energy, 6),
        "high_freq_energy": round(high_energy, 6),
        "spectral_entropy": round(ent, 6),
        "radial_profile": radial,
    }


def fft_log_spectrum_uint8(gray: np.ndarray) -> np.ndarray:
    """Return a [0, 255] uint8 visualization of the centered 2D FFT log magnitude spectrum."""
    clean = np.nan_to_num(gray.astype(np.float64), nan=0.0)
    f_shift = np.fft.fftshift(np.fft.fft2(clean - float(np.mean(clean))))
    mag = np.log1p(np.abs(f_shift))
    m_max = float(mag.max())
    if m_max <= 1e-12:
        return np.zeros(gray.shape, dtype=np.uint8)
    return np.clip(np.rint(mag / m_max * 255.0), 0, 255).astype(np.uint8)
