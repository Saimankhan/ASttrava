# ruff: noqa: RUF001
"""Deterministic Digital Image Processing (DIP) engine for Astrava.

Pure NumPy + SciPy + Pillow implementations covering the six core areas of
digital image processing, operating on Astrava's offline-cached satellite
imagery (EOx Sentinel-2), elevation rasters (AWS Terrarium DEM), global NASA
predictor rasters, planetary mosaics (LRO Moon / Viking Mars), or uploaded
images:

1. Point processing & histogram enhancement (grayscale, negative, contrast
   stretch, gamma, log transform, histogram equalization).
2. Spatial filtering (box blur, Gaussian smoothing, median filter, Laplacian
   sharpening, unsharp masking).
3. Edge detection & gradient operators (Sobel, Prewitt, Laplacian of Gaussian,
   multi-stage Canny with non-maximum suppression and hysteresis).
4. Segmentation & morphological processing (global threshold, Otsu's automatic
   threshold, binary erosion, dilation, opening, closing, morphological
   gradient).
5. Frequency domain filtering via 2D FFT (magnitude spectrum, Ideal, Gaussian,
   and Butterworth low-pass / high-pass filters).
6. Planetary & remote-sensing pipelines (landing-zone hazard segmentation,
   thermal pseudocolor mapping, low-sun photometric hillshading).

Every run returns quantitative image quality metrics (mean, standard deviation,
Shannon entropy, RMS contrast, MSE, PSNR, windowed SSIM, and 256-bin luminance
histograms before and after processing).
"""

from __future__ import annotations

import base64
import io
import math
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

MAX_DIM = 512  # cap processing resolution for crisp, sub-second interactive feedback

# ---------------------------------------------------------------------------
# Operation catalogue (metadata + parameter specs + mathematical formulas)
# ---------------------------------------------------------------------------

CATEGORIES: list[dict[str, str]] = [
    {"id": "point", "label": "Point & Histogram"},
    {"id": "spatial", "label": "Spatial Filters"},
    {"id": "edge", "label": "Edge Detection"},
    {"id": "morphology", "label": "Segmentation & Morphology"},
    {"id": "frequency", "label": "Frequency (2D FFT)"},
    {"id": "planetary", "label": "Planetary DIP"},
]

OPERATIONS: dict[str, dict[str, Any]] = {
    # 1. Point processing & histogram enhancement
    "grayscale": {
        "category": "point",
        "name": "Luminance Grayscale",
        "formula": "Y = 0.299 R + 0.587 G + 0.114 B",
        "description": (
            "Converts an RGB image to perceptual luminance using ITU-R BT.601 "
            "weights matched to human photopic sensitivity."
        ),
        "params": [],
    },
    "negative": {
        "category": "point",
        "name": "Image Negative",
        "formula": "s = (L - 1) - r = 255 - r",
        "description": (
            "Inverts pixel intensities to enhance bright detail embedded in "
            "dark shadowed terrain (such as lunar crater interiors)."
        ),
        "params": [],
    },
    "contrast_stretch": {
        "category": "point",
        "name": "Contrast Stretching",
        "formula": "s = 255 · clip((r - r_low) / (r_high - r_low), 0, 1)",
        "description": (
            "Piecewise-linear intensity normalization between the lower and "
            "upper percentiles, expanding low-contrast satellite scenes to the "
            "full 8-bit dynamic range."
        ),
        "params": [
            {"id": "low_pct", "label": "Low percentile (%)", "min": 0, "max": 20, "step": 1, "default": 2},
            {"id": "high_pct", "label": "High percentile (%)", "min": 80, "max": 100, "step": 1, "default": 98},
        ],
    },
    "gamma": {
        "category": "point",
        "name": "Gamma (Power-Law) Transform",
        "formula": "s = 255 · (r / 255)^γ",
        "description": (
            "Non-linear intensity mapping. γ < 1 brightens shadowed regions "
            "(useful for low-sun polar craters); γ > 1 compresses bright glare."
        ),
        "params": [
            {"id": "gamma", "label": "Gamma (γ)", "min": 0.2, "max": 3.0, "step": 0.1, "default": 0.6},
        ],
    },
    "log_transform": {
        "category": "point",
        "name": "Logarithmic Transform",
        "formula": "s = c · log(1 + r),  c = 255 / log(1 + 255)",
        "description": (
            "Expands narrow dark intensity bands while compressing high-value "
            "highlights—standard for dynamic-range compression and Fourier spectra."
        ),
        "params": [
            {"id": "gain", "label": "Gain multiplier", "min": 0.5, "max": 2.0, "step": 0.1, "default": 1.0},
        ],
    },
    "hist_eq": {
        "category": "point",
        "name": "Histogram Equalization",
        "formula": "s_k = round((L - 1) · Σ_{j=0..k} p_r(r_j))",
        "description": (
            "Maps pixel intensities through the cumulative distribution function "
            "(CDF) to flatten the histogram and maximize global contrast."
        ),
        "params": [],
    },
    # 2. Spatial filtering
    "box_blur": {
        "category": "spatial",
        "name": "Box (Mean) Low-Pass Filter",
        "formula": "g(x,y) = (1 / k²) Σ_{i,j} f(x+i, y+j)",
        "description": (
            "Uniform spatial averaging kernel that attenuates high-frequency "
            "sensor noise at the cost of blurring fine terrain edges."
        ),
        "params": [
            {"id": "kernel_size", "label": "Kernel size (k × k)", "min": 3, "max": 15, "step": 2, "default": 5},
        ],
    },
    "gaussian_blur": {
        "category": "spatial",
        "name": "Gaussian Smoothing",
        "formula": "G(x,y) = (1 / 2πσ²) exp(-(x² + y²) / 2σ²)",
        "description": (
            "Isotropic weighted spatial smoothing that suppresses noise without "
            "introducing the ringing artifacts of a uniform box kernel."
        ),
        "params": [
            {"id": "sigma", "label": "Sigma (σ)", "min": 0.5, "max": 8.0, "step": 0.5, "default": 2.0},
        ],
    },
    "median_filter": {
        "category": "spatial",
        "name": "Median Filter (Non-Linear)",
        "formula": "g(x,y) = median { f(x+i, y+j) : (i,j) ∈ W_k }",
        "description": (
            "Order-statistic filter that eliminates salt-and-pepper / impulse "
            "noise while preserving sharp ridge and crater edges."
        ),
        "params": [
            {"id": "kernel_size", "label": "Window size (k × k)", "min": 3, "max": 11, "step": 2, "default": 5},
        ],
    },
    "laplacian_sharpen": {
        "category": "spatial",
        "name": "Laplacian Sharpening",
        "formula": "g(x,y) = f(x,y) - c · ∇²f(x,y)",
        "description": (
            "Adds the isotropic second-order spatial derivative back to the "
            "image to accentuate fine geological lineaments and crater rims."
        ),
        "params": [
            {"id": "strength", "label": "Sharpening factor (c)", "min": 0.1, "max": 2.5, "step": 0.1, "default": 0.8},
        ],
    },
    "unsharp_mask": {
        "category": "spatial",
        "name": "Unsharp Masking",
        "formula": "g = f + k · (f - G_σ * f)",
        "description": (
            "Subtracts a Gaussian-blurred copy to isolate high-frequency detail "
            "and amplifies it by factor k for crisp satellite enhancement."
        ),
        "params": [
            {"id": "sigma", "label": "Blur sigma (σ)", "min": 0.5, "max": 5.0, "step": 0.5, "default": 2.0},
            {"id": "amount", "label": "Boost amount (k)", "min": 0.2, "max": 3.0, "step": 0.2, "default": 1.5},
        ],
    },
    # 3. Edge detection & gradient operators
    "sobel": {
        "category": "edge",
        "name": "Sobel Gradient Magnitude",
        "formula": "|∇I| = √(G_x² + G_y²),  G_x = [-1 0 1; -2 0 2; -1 0 1] * I",
        "description": (
            "First-order derivative operator with built-in perpendicular "
            "smoothing; detects terrain escarpments, ridges, and crater rims."
        ),
        "params": [],
    },
    "prewitt": {
        "category": "edge",
        "name": "Prewitt Gradient Magnitude",
        "formula": "|∇I| = √(P_x² + P_y²),  P_x = [-1 0 1; -1 0 1; -1 0 1] * I",
        "description": (
            "Uniformly weighted first-order gradient mask for horizontal and "
            "vertical edge response."
        ),
        "params": [],
    },
    "log_edge": {
        "category": "edge",
        "name": "Laplacian of Gaussian (LoG)",
        "formula": "LoG(x,y) = ∇²(G_σ * I)",
        "description": (
            "Combines Gaussian noise suppression with second-order Laplacian "
            "response to highlight circular structures and crater rims."
        ),
        "params": [
            {"id": "sigma", "label": "Scale sigma (σ)", "min": 0.5, "max": 5.0, "step": 0.5, "default": 1.5},
        ],
    },
    "canny": {
        "category": "edge",
        "name": "Canny Edge Detector",
        "formula": "Gaussian(σ) → Sobel |∇I|, θ → NMS → Hysteresis(T_low, T_high)",
        "description": (
            "Optimal multi-stage edge detector implemented from scratch: "
            "Gaussian smoothing, Sobel gradients, directional non-maximum "
            "suppression, and double-threshold hysteresis edge tracking."
        ),
        "params": [
            {"id": "sigma", "label": "Gaussian σ", "min": 0.5, "max": 4.0, "step": 0.2, "default": 1.4},
            {"id": "low_ratio", "label": "Low threshold ratio", "min": 0.02, "max": 0.30, "step": 0.02, "default": 0.08},
            {"id": "high_ratio", "label": "High threshold ratio", "min": 0.10, "max": 0.60, "step": 0.02, "default": 0.20},
        ],
    },
    # 4. Segmentation & morphological processing
    "threshold": {
        "category": "morphology",
        "name": "Global Binary Threshold",
        "formula": "g(x,y) = 255 if f(x,y) ≥ T else 0",
        "description": (
            "Partitions the image into foreground and background regions at "
            "fixed intensity threshold T."
        ),
        "params": [
            {"id": "threshold", "label": "Threshold (T)", "min": 0, "max": 255, "step": 5, "default": 128},
        ],
    },
    "otsu": {
        "category": "morphology",
        "name": "Otsu's Automatic Threshold",
        "formula": "T* = argmax_t [ ω_0(t) ω_1(t) (μ_0(t) - μ_1(t))² ]",
        "description": (
            "Automatically finds the optimal threshold T* that maximizes "
            "between-class intensity variance without manual tuning."
        ),
        "params": [],
    },
    "erode": {
        "category": "morphology",
        "name": "Morphological Erosion",
        "formula": "A ⊖ B = { z : (B)_z ⊆ A }",
        "description": (
            "Shrinks foreground regions (binarized via Otsu) using a k × k "
            "structuring element, eliminating isolated bright speckles."
        ),
        "params": [
            {"id": "kernel_size", "label": "Structuring element (k × k)", "min": 3, "max": 11, "step": 2, "default": 3},
        ],
    },
    "dilate": {
        "category": "morphology",
        "name": "Morphological Dilation",
        "formula": "A ⊕ B = { z : (B̂)_z ∩ A ≠ ∅ }",
        "description": (
            "Expands foreground regions (binarized via Otsu) to bridge narrow "
            "breaks and thicken connected features."
        ),
        "params": [
            {"id": "kernel_size", "label": "Structuring element (k × k)", "min": 3, "max": 11, "step": 2, "default": 3},
        ],
    },
    "opening": {
        "category": "morphology",
        "name": "Morphological Opening",
        "formula": "A ∘ B = (A ⊖ B) ⊕ B",
        "description": (
            "Erosion followed by dilation: removes small bright noise islands "
            "while preserving the size and shape of larger regions."
        ),
        "params": [
            {"id": "kernel_size", "label": "Structuring element (k × k)", "min": 3, "max": 11, "step": 2, "default": 5},
        ],
    },
    "closing": {
        "category": "morphology",
        "name": "Morphological Closing",
        "formula": "A • B = (A ⊕ B) ⊖ B",
        "description": (
            "Dilation followed by erosion: fills dark interior holes and "
            "connects closely spaced terrain patches."
        ),
        "params": [
            {"id": "kernel_size", "label": "Structuring element (k × k)", "min": 3, "max": 11, "step": 2, "default": 5},
        ],
    },
    "morph_gradient": {
        "category": "morphology",
        "name": "Morphological Gradient",
        "formula": "g = (f ⊕ B) - (f ⊖ B)",
        "description": (
            "Difference between grayscale dilation and erosion, extracting "
            "crisp structural boundaries with tunable thickness."
        ),
        "params": [
            {"id": "kernel_size", "label": "Structuring element (k × k)", "min": 3, "max": 9, "step": 2, "default": 3},
        ],
    },
    # 5. Frequency domain (2D FFT)
    "fft_spectrum": {
        "category": "frequency",
        "name": "2D FFT Log Magnitude Spectrum",
        "formula": "S(u,v) = log(1 + |F(u,v)|),  F = fftshift(FFT2(f))",
        "description": (
            "Transforms the spatial image into the 2D frequency domain; low "
            "spatial frequencies sit at the center and directional ridges appear "
            "as perpendicular radial streaks."
        ),
        "params": [],
    },
    "ideal_lpf": {
        "category": "frequency",
        "name": "Ideal Low-Pass Filter (ILPF)",
        "formula": "H(u,v) = 1 if D(u,v) ≤ D_0 else 0",
        "description": (
            "Sharp circular cutoff in the Fourier plane; demonstrates both "
            "smoothing and the classic Gibbs ringing artifact."
        ),
        "params": [
            {"id": "cutoff", "label": "Cutoff radius (D₀ px)", "min": 5, "max": 150, "step": 5, "default": 35},
        ],
    },
    "ideal_hpf": {
        "category": "frequency",
        "name": "Ideal High-Pass Filter (IHPF)",
        "formula": "H(u,v) = 0 if D(u,v) ≤ D_0 else 1",
        "description": (
            "Blocks low-frequency background illumination and retains sharp "
            "high-frequency edges and fine surface textures."
        ),
        "params": [
            {"id": "cutoff", "label": "Cutoff radius (D₀ px)", "min": 5, "max": 120, "step": 5, "default": 20},
        ],
    },
    "gaussian_lpf": {
        "category": "frequency",
        "name": "Gaussian Low-Pass Filter (GLPF)",
        "formula": "H(u,v) = exp(-D(u,v)² / (2 D_0²))",
        "description": (
            "Smooth frequency-domain roll-off with zero spatial ringing—the "
            "Fourier dual of spatial Gaussian smoothing."
        ),
        "params": [
            {"id": "cutoff", "label": "Cutoff radius (D₀ px)", "min": 5, "max": 150, "step": 5, "default": 35},
        ],
    },
    "gaussian_hpf": {
        "category": "frequency",
        "name": "Gaussian High-Pass Filter (GHPF)",
        "formula": "H(u,v) = 1 - exp(-D(u,v)² / (2 D_0²))",
        "description": (
            "Smoothly attenuates slow illumination gradients while extracting "
            "clean, ringing-free fine surface structure."
        ),
        "params": [
            {"id": "cutoff", "label": "Cutoff radius (D₀ px)", "min": 5, "max": 120, "step": 5, "default": 20},
        ],
    },
    "butterworth_lpf": {
        "category": "frequency",
        "name": "Butterworth Low-Pass Filter (BLPF)",
        "formula": "H(u,v) = 1 / [1 + (D(u,v) / D_0)^(2n)]",
        "description": (
            "Tunable transition steepness via filter order n: low n behaves "
            "like Gaussian, high n approaches the sharp Ideal cutoff."
        ),
        "params": [
            {"id": "cutoff", "label": "Cutoff radius (D₀ px)", "min": 5, "max": 150, "step": 5, "default": 35},
            {"id": "order", "label": "Filter order (n)", "min": 1, "max": 6, "step": 1, "default": 2},
        ],
    },
    "butterworth_hpf": {
        "category": "frequency",
        "name": "Butterworth High-Pass Filter (BHPF)",
        "formula": "H(u,v) = 1 / [1 + (D_0 / D(u,v))^(2n)]",
        "description": (
            "High-pass frequency filter with controllable roll-off order n for "
            "tunable edge and texture isolation."
        ),
        "params": [
            {"id": "cutoff", "label": "Cutoff radius (D₀ px)", "min": 5, "max": 120, "step": 5, "default": 20},
            {"id": "order", "label": "Filter order (n)", "min": 1, "max": 6, "step": 1, "default": 2},
        ],
    },
    # 6. Planetary & remote-sensing pipelines
    "hazard_segmentation": {
        "category": "planetary",
        "name": "Landing Hazard Segmentation",
        "formula": "Hazard = Close(Open(|∇I| ≥ T_haz))  →  Green: Safe, Red: Hazard",
        "description": (
            "End-to-end planetary DIP pipeline: computes local Sobel terrain "
            "gradient, thresholds steep slopes/scarps, cleans noise with "
            "morphological opening & closing, and measures safe landing area %."
        ),
        "params": [
            {"id": "hazard_threshold", "label": "Gradient threshold", "min": 10, "max": 120, "step": 5, "default": 35},
            {"id": "kernel_size", "label": "Morph kernel (k × k)", "min": 3, "max": 11, "step": 2, "default": 5},
        ],
    },
    "false_color_thermal": {
        "category": "planetary",
        "name": "Pseudocolor Thermal Mapping",
        "formula": "RGB(x,y) = LUT_thermal(norm(Y(x,y)))",
        "description": (
            "Maps single-channel intensity/elevation through a perceptual "
            "perceptually-ordered thermal colormap (indigo → crimson → amber → white)."
        ),
        "params": [],
    },
    "hillshade_enhance": {
        "category": "planetary",
        "name": "Low-Sun Photometric Hillshade",
        "formula": "S = cos(z)cos(α) + sin(z)sin(α)cos(φ - β)",
        "description": (
            "Applies Lambertian surface shading to image/DEM relief at custom "
            "solar azimuth and altitude—set altitude to 1.5°–5° to mimic Lunar "
            "South Pole grazing illumination."
        ),
        "params": [
            {"id": "azimuth", "label": "Sun azimuth (°)", "min": 0, "max": 360, "step": 15, "default": 315},
            {"id": "altitude", "label": "Sun altitude (°)", "min": 2, "max": 75, "step": 1, "default": 12},
            {"id": "exaggeration", "label": "Relief gain", "min": 0.5, "max": 6.0, "step": 0.5, "default": 2.0},
        ],
    },
}


# ---------------------------------------------------------------------------
# Helpers: image conversion, encoding, colormaps
# ---------------------------------------------------------------------------


def ensure_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    """Convert 2D or 3D image array to HxWx3 uint8."""
    if arr.ndim == 2:
        g = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return np.clip(np.rint(arr[..., :3]), 0, 255).astype(np.uint8)
    raise ValueError(f"unsupported image shape {arr.shape}")


def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 perceptual luminance as float64 in [0, 255]."""
    if rgb.ndim == 2:
        return rgb.astype(np.float64)
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    return 0.299 * r + 0.587 * g + 0.114 * b


def resize_cap(rgb: np.ndarray, max_dim: int = MAX_DIM) -> np.ndarray:
    """Downscale image preserving aspect ratio if larger than max_dim."""
    h, w = rgb.shape[:2]
    if max(h, w) <= max_dim:
        return ensure_rgb_uint8(rgb)
    scale = max_dim / max(h, w)
    new_w = max(16, round(w * scale))
    new_h = max(16, round(h * scale))
    im = Image.fromarray(ensure_rgb_uint8(rgb))
    return np.asarray(im.resize((new_w, new_h), Image.Resampling.LANCZOS))


def encode_png_b64(rgb: np.ndarray) -> str:
    """Encode an HxWx3 or HxW array as a base64 PNG data string (without prefix)."""
    buf = io.BytesIO()
    Image.fromarray(ensure_rgb_uint8(rgb)).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_uploaded_image(b64_data: str) -> np.ndarray:
    """Decode base64 image (raw or data URL) into capped HxWx3 uint8 RGB."""
    if "," in b64_data and b64_data.lstrip().startswith("data:"):
        b64_data = b64_data.split(",", 1)[1]
    raw = base64.b64decode(b64_data)
    with Image.open(io.BytesIO(raw)) as im:
        arr = np.asarray(im.convert("RGB"))
    return resize_cap(arr)


def raster_to_grayscale_rgb(grid: np.ndarray) -> np.ndarray:
    """Normalize a 2D float raster (ignoring NaNs) to 0..255 uint8 RGB."""
    finite = np.isfinite(grid)
    if not finite.any():
        return np.zeros((*grid.shape, 3), dtype=np.uint8)
    vals = grid[finite]
    lo, hi = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
    if hi <= lo:
        hi = lo + 1.0
    norm = np.clip((grid - lo) / (hi - lo), 0.0, 1.0)
    norm = np.where(finite, norm, 0.0)
    u8 = np.rint(norm * 255.0).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def _thermal_lut() -> np.ndarray:
    """256x3 thermal pseudocolor lookup table (black -> indigo -> crimson -> amber -> white)."""
    stops = np.array([0.0, 0.22, 0.50, 0.78, 1.0])
    colors = np.array(
        [
            [8, 8, 22],
            [52, 22, 118],
            [205, 32, 58],
            [248, 166, 36],
            [255, 250, 232],
        ],
        dtype=np.float64,
    )
    x = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.rint(np.interp(x, stops, colors[:, c])).astype(np.uint8)
    return lut


THERMAL_LUT = _thermal_lut()


# ---------------------------------------------------------------------------
# Quantitative metrics & histograms
# ---------------------------------------------------------------------------


def histogram_256(gray: np.ndarray) -> list[int]:
    """256-bin intensity histogram for a grayscale array in [0, 255]."""
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    counts = np.bincount(u8.ravel(), minlength=256)
    return [int(c) for c in counts]


def shannon_entropy(gray: np.ndarray) -> float:
    """Shannon entropy H = -Σ p_i log2(p_i) in bits."""
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    counts = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def image_stats(gray: np.ndarray) -> dict[str, float]:
    """Summary statistics for a grayscale image."""
    g = np.clip(gray.astype(np.float64), 0.0, 255.0)
    mean = float(g.mean())
    std = float(g.std())
    return {
        "mean": round(mean, 2),
        "std": round(std, 2),
        "min": round(float(g.min()), 2),
        "max": round(float(g.max()), 2),
        "entropy_bits": round(shannon_entropy(g), 3),
        "rms_contrast": round(std / 255.0, 4),
    }


def compute_ssim(img1: np.ndarray, img2: np.ndarray, sigma: float = 1.5) -> float:
    """Windowed Structural Similarity Index (Wang et al., 2004) on [0, 255] grayscale."""
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_x = ndimage.gaussian_filter(x, sigma=sigma)
    mu_y = ndimage.gaussian_filter(y, sigma=sigma)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = np.maximum(ndimage.gaussian_filter(x * x, sigma=sigma) - mu_x2, 0.0)
    sigma_y2 = np.maximum(ndimage.gaussian_filter(y * y, sigma=sigma) - mu_y2, 0.0)
    sigma_xy = ndimage.gaussian_filter(x * y, sigma=sigma) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.where(den == 0.0, 1.0, den)
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))


def quality_metrics(orig_gray: np.ndarray, proc_gray: np.ndarray) -> dict[str, float | None]:
    """MSE, PSNR (dB), and SSIM between original and processed grayscale images."""
    diff = orig_gray.astype(np.float64) - proc_gray.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr: float | None = None if mse <= 1e-12 else round(float(10.0 * math.log10((255.0**2) / mse)), 2)
    ssim = round(compute_ssim(orig_gray, proc_gray), 4)
    return {
        "mse": round(mse, 2),
        "psnr_db": psnr,
        "ssim": ssim,
    }


# ---------------------------------------------------------------------------
# Core DIP algorithms
# ---------------------------------------------------------------------------


def otsu_threshold(gray: np.ndarray) -> int:
    """Compute optimal Otsu threshold T* in [0, 255] maximizing between-class variance."""
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    hist = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    sigma_b2 = np.where(denom > 1e-12, ((mu_t * omega - mu) ** 2) / np.where(denom > 1e-12, denom, 1.0), 0.0)
    return int(np.argmax(sigma_b2))


def canny_edges(gray: np.ndarray, sigma: float = 1.4, low_ratio: float = 0.08, high_ratio: float = 0.20) -> np.ndarray:
    """Full multi-stage Canny edge detector (pure NumPy + SciPy).

    Stages:
      1. Gaussian smoothing (sigma)
      2. Sobel gradient magnitude and direction
      3. 4-direction Non-Maximum Suppression (0, 45, 90, 135 deg)
      4. Double thresholding (strong >= high, weak >= low)
      5. Hysteresis connectivity (binary_propagation from strong edges through weak edges)
    """
    smooth = ndimage.gaussian_filter(gray.astype(np.float64), sigma=max(0.1, sigma))
    gx = ndimage.sobel(smooth, axis=1)
    gy = ndimage.sobel(smooth, axis=0)
    mag = np.hypot(gx, gy)
    if mag.max() > 0:
        mag = mag / mag.max()

    angle = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    # Quantize gradient angle into 4 sectors: 0 (E-W), 45 (NE-SW), 90 (N-S), 135 (NW-SE)
    padded = np.pad(mag, 1, mode="edge")
    c = mag
    e_w = np.maximum(padded[1:-1, 2:], padded[1:-1, :-2])
    n_s = np.maximum(padded[2:, 1:-1], padded[:-2, 1:-1])
    ne_sw = np.maximum(padded[:-2, 2:], padded[2:, :-2])
    nw_se = np.maximum(padded[:-2, :-2], padded[2:, 2:])

    nms = np.zeros_like(mag)
    m0 = (angle < 22.5) | (angle >= 157.5)
    m45 = (angle >= 22.5) & (angle < 67.5)
    m90 = (angle >= 67.5) & (angle < 112.5)
    m135 = (angle >= 112.5) & (angle < 157.5)

    nms[m0] = np.where(c[m0] >= e_w[m0], c[m0], 0.0)
    nms[m45] = np.where(c[m45] >= ne_sw[m45], c[m45], 0.0)
    nms[m90] = np.where(c[m90] >= n_s[m90], c[m90], 0.0)
    nms[m135] = np.where(c[m135] >= nw_se[m135], c[m135], 0.0)

    high = max(low_ratio, high_ratio)
    low = min(low_ratio, high_ratio)
    strong = nms >= high
    weak = nms >= low
    edges = ndimage.binary_propagation(strong, structure=np.ones((3, 3), dtype=bool), mask=weak)
    return (edges.astype(np.uint8)) * 255


def _fft_filter(gray: np.ndarray, kind: str, cutoff: float, order: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Apply a 2D frequency-domain filter and return (filtered_uint8, log_spectrum_uint8)."""
    h, w = gray.shape
    f_shift = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))

    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(yy - cy, xx - cx)
    d0 = max(1.0, float(cutoff))

    if kind == "fft_spectrum":
        h_mask = np.ones((h, w), dtype=np.float64)
    elif kind == "ideal_lpf":
        h_mask = (dist <= d0).astype(np.float64)
    elif kind == "ideal_hpf":
        h_mask = (dist > d0).astype(np.float64)
    elif kind == "gaussian_lpf":
        h_mask = np.exp(-(dist * dist) / (2.0 * d0 * d0))
    elif kind == "gaussian_hpf":
        h_mask = 1.0 - np.exp(-(dist * dist) / (2.0 * d0 * d0))
    elif kind == "butterworth_lpf":
        h_mask = 1.0 / (1.0 + (dist / d0) ** (2 * max(1, order)))
    elif kind == "butterworth_hpf":
        safe_d = np.where(dist == 0.0, 1e-6, dist)
        h_mask = 1.0 / (1.0 + (d0 / safe_d) ** (2 * max(1, order)))
        h_mask[int(cy), int(cx)] = 0.0
    else:
        raise ValueError(f"unknown frequency filter {kind!r}")

    filtered_f = f_shift * h_mask
    mag_spec = np.log1p(np.abs(filtered_f))
    if mag_spec.max() > 0:
        spec_u8 = np.rint(mag_spec / mag_spec.max() * 255.0).astype(np.uint8)
    else:
        spec_u8 = np.zeros((h, w), dtype=np.uint8)

    if kind == "fft_spectrum":
        return spec_u8, spec_u8

    spatial = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_f)))
    if kind.endswith("_hpf"):
        # High-pass output has zero DC; normalize |spatial| or shift to visible 0..255
        spatial = spatial - spatial.min()
        if spatial.max() > 0:
            spatial = spatial / spatial.max() * 255.0
    out_u8 = np.clip(np.rint(spatial), 0, 255).astype(np.uint8)
    return out_u8, spec_u8


def _odd_kernel(val: Any, lo: int = 3, hi: int = 15, default: int = 5) -> int:
    k = round(float(val)) if val is not None else default
    k = max(lo, min(hi, k))
    if k % 2 == 0:
        k += 1
    return min(k, hi)


def _float_param(params: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    raw = params.get(key, default)
    val = float(default if raw is None else raw)
    return max(lo, min(hi, val))


def apply_operation(rgb_input: np.ndarray, operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run a single deterministic DIP operation and return images, histograms, and metrics."""
    if operation not in OPERATIONS:
        raise ValueError(f"unknown DIP operation {operation!r}")

    p = params or {}
    orig_rgb = resize_cap(rgb_input)
    orig_gray = to_grayscale(orig_rgb)
    extra: dict[str, Any] = {}
    spectrum_rgb: np.ndarray | None = None

    # --- 1. Point processing & histogram enhancement ---
    if operation == "grayscale":
        proc_rgb = ensure_rgb_uint8(orig_gray)

    elif operation == "negative":
        proc_rgb = 255 - orig_rgb

    elif operation == "contrast_stretch":
        low_pct = _float_param(p, "low_pct", 2.0, 0.0, 40.0)
        high_pct = _float_param(p, "high_pct", 98.0, 60.0, 100.0)
        if high_pct <= low_pct:
            high_pct = min(100.0, low_pct + 1.0)
        out = np.zeros_like(orig_rgb, dtype=np.float64)
        for ch in range(3):
            channel = orig_rgb[..., ch].astype(np.float64)
            lo_v, hi_v = float(np.percentile(channel, low_pct)), float(np.percentile(channel, high_pct))
            if hi_v <= lo_v:
                out[..., ch] = channel
            else:
                out[..., ch] = np.clip((channel - lo_v) / (hi_v - lo_v), 0.0, 1.0) * 255.0
        proc_rgb = ensure_rgb_uint8(out)

    elif operation == "gamma":
        gamma_v = _float_param(p, "gamma", 0.6, 0.1, 5.0)
        out = 255.0 * np.power(orig_rgb.astype(np.float64) / 255.0, gamma_v)
        proc_rgb = ensure_rgb_uint8(out)
        extra["gamma"] = round(gamma_v, 2)

    elif operation == "log_transform":
        gain = _float_param(p, "gain", 1.0, 0.2, 3.0)
        c = (255.0 / math.log(256.0)) * gain
        out = c * np.log1p(orig_rgb.astype(np.float64))
        proc_rgb = ensure_rgb_uint8(out)

    elif operation == "hist_eq":
        u8 = np.clip(np.rint(orig_gray), 0, 255).astype(np.uint8)
        hist = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
        cdf = np.cumsum(hist)
        cdf_min = cdf[cdf > 0][0] if np.any(cdf > 0) else 0.0
        denom = max(1.0, float(u8.size) - float(cdf_min))
        lut = np.clip(np.rint((cdf - cdf_min) / denom * 255.0), 0, 255).astype(np.uint8)
        eq = lut[u8]
        proc_rgb = ensure_rgb_uint8(eq)

    # --- 2. Spatial filtering ---
    elif operation == "box_blur":
        k = _odd_kernel(p.get("kernel_size"), 3, 15, 5)
        out = np.stack([ndimage.uniform_filter(orig_rgb[..., c].astype(np.float64), size=k) for c in range(3)], axis=-1)
        proc_rgb = ensure_rgb_uint8(out)
        extra["kernel_size"] = k

    elif operation == "gaussian_blur":
        sigma = _float_param(p, "sigma", 2.0, 0.2, 10.0)
        out = np.stack([ndimage.gaussian_filter(orig_rgb[..., c].astype(np.float64), sigma=sigma) for c in range(3)], axis=-1)
        proc_rgb = ensure_rgb_uint8(out)
        extra["sigma"] = round(sigma, 2)

    elif operation == "median_filter":
        k = _odd_kernel(p.get("kernel_size"), 3, 11, 5)
        out = np.stack([ndimage.median_filter(orig_rgb[..., c], size=k) for c in range(3)], axis=-1)
        proc_rgb = ensure_rgb_uint8(out)
        extra["kernel_size"] = k

    elif operation == "laplacian_sharpen":
        strength = _float_param(p, "strength", 0.8, 0.1, 3.0)
        out = np.zeros_like(orig_rgb, dtype=np.float64)
        for c in range(3):
            ch = orig_rgb[..., c].astype(np.float64)
            lap = ndimage.laplace(ch)
            out[..., c] = ch - strength * lap
        proc_rgb = ensure_rgb_uint8(out)
        extra["strength"] = round(strength, 2)

    elif operation == "unsharp_mask":
        sigma = _float_param(p, "sigma", 2.0, 0.3, 6.0)
        amount = _float_param(p, "amount", 1.5, 0.1, 4.0)
        out = np.zeros_like(orig_rgb, dtype=np.float64)
        for c in range(3):
            ch = orig_rgb[..., c].astype(np.float64)
            blur = ndimage.gaussian_filter(ch, sigma=sigma)
            out[..., c] = ch + amount * (ch - blur)
        proc_rgb = ensure_rgb_uint8(out)

    # --- 3. Edge detection & gradient operators ---
    elif operation == "sobel":
        gx = ndimage.sobel(orig_gray, axis=1)
        gy = ndimage.sobel(orig_gray, axis=0)
        mag = np.hypot(gx, gy)
        mag = (mag / mag.max() * 255.0) if mag.max() > 0 else mag
        proc_rgb = ensure_rgb_uint8(mag)
        extra["mean_gradient"] = round(float(mag.mean()), 2)

    elif operation == "prewitt":
        px = ndimage.prewitt(orig_gray, axis=1)
        py = ndimage.prewitt(orig_gray, axis=0)
        mag = np.hypot(px, py)
        mag = (mag / mag.max() * 255.0) if mag.max() > 0 else mag
        proc_rgb = ensure_rgb_uint8(mag)
        extra["mean_gradient"] = round(float(mag.mean()), 2)

    elif operation == "log_edge":
        sigma = _float_param(p, "sigma", 1.5, 0.3, 6.0)
        resp = np.abs(ndimage.gaussian_laplace(orig_gray, sigma=sigma))
        resp = (resp / resp.max() * 255.0) if resp.max() > 0 else resp
        proc_rgb = ensure_rgb_uint8(resp)

    elif operation == "canny":
        sigma = _float_param(p, "sigma", 1.4, 0.4, 5.0)
        low_r = _float_param(p, "low_ratio", 0.08, 0.01, 0.45)
        high_r = _float_param(p, "high_ratio", 0.20, 0.05, 0.80)
        edges = canny_edges(orig_gray, sigma=sigma, low_ratio=low_r, high_ratio=high_r)
        proc_rgb = ensure_rgb_uint8(edges)
        extra["edge_density_pct"] = round(float((edges > 0).mean() * 100.0), 2)

    # --- 4. Segmentation & morphological processing ---
    elif operation == "threshold":
        t = round(_float_param(p, "threshold", 128.0, 0.0, 255.0))
        mask = (orig_gray >= t).astype(np.uint8) * 255
        proc_rgb = ensure_rgb_uint8(mask)
        extra["threshold"] = t
        extra["foreground_pct"] = round(float((mask > 0).mean() * 100.0), 2)

    elif operation == "otsu":
        t_opt = otsu_threshold(orig_gray)
        mask = (orig_gray >= t_opt).astype(np.uint8) * 255
        proc_rgb = ensure_rgb_uint8(mask)
        extra["otsu_threshold"] = t_opt
        extra["foreground_pct"] = round(float((mask > 0).mean() * 100.0), 2)

    elif operation in {"erode", "dilate", "opening", "closing"}:
        k = _odd_kernel(p.get("kernel_size"), 3, 11, 5 if operation in {"opening", "closing"} else 3)
        t_opt = otsu_threshold(orig_gray)
        binary = orig_gray >= t_opt
        struct = np.ones((k, k), dtype=bool)
        if operation == "erode":
            res = ndimage.binary_erosion(binary, structure=struct)
        elif operation == "dilate":
            res = ndimage.binary_dilation(binary, structure=struct)
        elif operation == "opening":
            res = ndimage.binary_opening(binary, structure=struct)
        else:
            res = ndimage.binary_closing(binary, structure=struct)
        proc_rgb = ensure_rgb_uint8(res.astype(np.uint8) * 255)
        extra["otsu_threshold"] = t_opt
        extra["kernel_size"] = k
        extra["foreground_pct"] = round(float(res.mean() * 100.0), 2)

    elif operation == "morph_gradient":
        k = _odd_kernel(p.get("kernel_size"), 3, 9, 3)
        dil = ndimage.grey_dilation(orig_gray, size=(k, k))
        ero = ndimage.grey_erosion(orig_gray, size=(k, k))
        grad = np.clip(dil - ero, 0.0, 255.0)
        proc_rgb = ensure_rgb_uint8(grad)
        extra["kernel_size"] = k

    # --- 5. Frequency domain (2D FFT) ---
    elif operation in {
        "fft_spectrum",
        "ideal_lpf",
        "ideal_hpf",
        "gaussian_lpf",
        "gaussian_hpf",
        "butterworth_lpf",
        "butterworth_hpf",
    }:
        cutoff = _float_param(p, "cutoff", 35.0 if "lpf" in operation else 20.0, 3.0, 200.0)
        order = round(_float_param(p, "order", 2.0, 1.0, 8.0))
        out_u8, spec_u8 = _fft_filter(orig_gray, operation, cutoff=cutoff, order=order)
        proc_rgb = ensure_rgb_uint8(out_u8)
        spectrum_rgb = ensure_rgb_uint8(spec_u8)
        if operation != "fft_spectrum":
            extra["cutoff_radius_px"] = round(cutoff, 1)

    # --- 6. Planetary & remote-sensing pipelines ---
    elif operation == "hazard_segmentation":
        thresh = _float_param(p, "hazard_threshold", 35.0, 5.0, 180.0)
        k = _odd_kernel(p.get("kernel_size"), 3, 11, 5)
        smooth = ndimage.gaussian_filter(orig_gray, sigma=1.2)
        gx = ndimage.sobel(smooth, axis=1)
        gy = ndimage.sobel(smooth, axis=0)
        mag = np.hypot(gx, gy)
        mag_norm = (mag / mag.max() * 255.0) if mag.max() > 0 else mag
        raw_hazard = mag_norm >= thresh
        struct = np.ones((k, k), dtype=bool)
        clean_hazard = ndimage.binary_closing(ndimage.binary_opening(raw_hazard, structure=struct), structure=struct)

        # Blend original imagery with Green (safe flat landing zone) / Red (steep hazard)
        base = orig_rgb.astype(np.float64) * 0.55
        overlay = np.zeros_like(base)
        overlay[~clean_hazard] = [28.0, 196.0, 118.0]  # safe flat zone
        overlay[clean_hazard] = [235.0, 42, 68.0]  # hazard zone
        proc_rgb = ensure_rgb_uint8(base + overlay * 0.45)

        hazard_pct = float(clean_hazard.mean() * 100.0)
        extra["safe_area_pct"] = round(100.0 - hazard_pct, 2)
        extra["hazard_area_pct"] = round(hazard_pct, 2)
        extra["hazard_threshold"] = round(thresh, 1)

    elif operation == "false_color_thermal":
        u8 = np.clip(np.rint(orig_gray), 0, 255).astype(np.uint8)
        proc_rgb = THERMAL_LUT[u8]

    elif operation == "hillshade_enhance":
        azimuth = _float_param(p, "azimuth", 315.0, 0.0, 360.0)
        altitude = _float_param(p, "altitude", 12.0, 1.0, 85.0)
        exag = _float_param(p, "exaggeration", 2.0, 0.2, 8.0)
        dz_dy, dz_dx = np.gradient(orig_gray * exag)
        slope = np.arctan(np.hypot(dz_dx, dz_dy) / 16.0)
        aspect = np.arctan2(-dz_dx, dz_dy)
        zenith = math.radians(90.0 - altitude)
        az = math.radians(azimuth)
        shade = np.cos(zenith) * np.cos(slope) + np.sin(zenith) * np.sin(slope) * np.cos(az - aspect)
        shade_u8 = np.clip(np.rint(np.clip(shade, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        proc_rgb = ensure_rgb_uint8(shade_u8)
        extra["sun_altitude_deg"] = round(altitude, 1)
        extra["sun_azimuth_deg"] = round(azimuth, 1)

    else:
        raise ValueError(f"unhandled operation {operation!r}")

    proc_gray = to_grayscale(proc_rgb)
    spec = OPERATIONS[operation]

    result: dict[str, Any] = {
        "operation": operation,
        "category": spec["category"],
        "name": spec["name"],
        "formula": spec["formula"],
        "description": spec["description"],
        "width": int(orig_rgb.shape[1]),
        "height": int(orig_rgb.shape[0]),
        "original_png_b64": encode_png_b64(orig_rgb),
        "processed_png_b64": encode_png_b64(proc_rgb),
        "spectrum_png_b64": encode_png_b64(spectrum_rgb) if spectrum_rgb is not None else None,
        "histograms": {
            "original": histogram_256(orig_gray),
            "processed": histogram_256(proc_gray),
        },
        "metrics": {
            "original": image_stats(orig_gray),
            "processed": image_stats(proc_gray),
            "comparison": quality_metrics(orig_gray, proc_gray),
            "extra": extra,
        },
    }
    return result
