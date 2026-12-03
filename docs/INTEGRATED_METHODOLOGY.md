# ASTRAVA — Integrated Environmental & Image Processing Similarity Methodology

## 1. Architecture Overview

Astrava integrates three deterministic, independently inspectable scientific engines:

1. **Engine One — Environmental Similarity ($S_e \in [0, 1]$):**  
   Preserved unchanged in `src/compute/similarity.py`. Computes a Weighted Geometric Mean across 9 co-registered Earth predictor rasters (`360 × 720`, `78,247` valid land cells):
   $$S_e(x) = \prod_{k=1}^{9} s_k(x)^{w_k / \sum_j w_j}$$
2. **Engine Two — Image Processing Similarity ($S_i \in [0, 1]$):**  
   Implemented in `src/compute/texture_analysis.py`, `src/compute/morphology_analysis.py`, `src/compute/frequency_analysis.py`, `src/compute/image_features.py`, and `src/compute/image_similarity.py` (reusing `src/compute/dip.py`). Extracts rotation- and shift-tolerant numerical feature vectors across five feature groups and computes:
   $$S_i = \frac{\sum_{j=1}^{5} w_j S_j}{\sum_{j=1}^{5} w_j}$$
   Default configurable feature-group weights: `texture: 0.25`, `edge: 0.20`, `morphology: 0.25`, `frequency: 0.20`, `histogram: 0.10`.
3. **Engine Three — Integrated Similarity Fusion ($S_c \in [0, 1]$):**  
   Implemented in `src/compute/feature_fusion.py`:
   $$S_c = \alpha S_e + \beta S_i, \quad \alpha + \beta = 1, \quad \alpha, \beta \in [0, 1]$$
   Initial experimental configuration: $\alpha = 0.60, \beta = 0.40$ (configurable via UI and API; **not claimed to be scientifically optimal**).
   - Environmental-only mode: $\alpha = 1.0, \beta = 0.0$.
   - Image-only mode: $\alpha = 0.0, \beta = 1.0$.
   - **Missing-Modality Policy:** Missing or invalid Earth imagery **never** silently becomes $S_i = 0$. Under `"unavailable"` (default), $S_c$ is returned as `null` (`available: false`). Under `"fallback_environmental"`, $S_c$ explicitly returns $S_e$ with `fallback_applied: true`.

---

## 2. Offline Image Coverage Audit (Verified on Disk)

| Modality | Dataset | Resolution / Coverage | `dataset_id` | `source_url` |
|---|---|---|---|---|
| **Moon Reference** | LRO WAC Global Mosaic | `4096 × 2048` RGB (~2.66 km/px), 100% lunar coverage | `nasa_lro_wac_global_mosaic` | https://trek.nasa.gov/moon/ |
| **Mars Reference** | Viking MDIM 2.1 Global Mosaic | `4096 × 2048` RGB (~5.20 km/px), 100% Martian coverage | `nasa_viking_mdim21_global_mosaic` | https://trek.nasa.gov/mars/ |
| **Earth Tier 1 (`sentinel2_z10`)** | EOxCloudless Sentinel-2 2020 | `1024 × 1024` (~150 m/px), **7 cached 4×4 site mosaics** (112 tiles) | `eox_s2cloudless_2020_z10` | https://s2maps.eu/ |
| **Earth Tier 2 (`bluemarble_thumb`)** | NASA GIBS Blue Marble Thumbnails | `320 × 320` RGB, **433 cached candidate cells** | `nasa_gibs_blue_marble_thumb` | https://nasa-gibs.github.io/gibs-api-docs/available-visualizations/ |
| **Earth Tier 3 (`bluemarble_hd`)** | NASA Blue Marble HD Global Mosaic | `8192 × 4096` RGB (~4.89 km/px), 100% global coverage | `nasa_gibs_blue_marble_hd` | https://nasa-gibs.github.io/gibs-api-docs/available-visualizations/ |

When `scoring_mode` is `"image"` or `"integrated"`, `/api/score` evaluates an eligible candidate pool (top spatially-separated environmental candidates plus all 7 cached high-res Sentinel-2 sites) and explicitly reports `image_coverage` rather than claiming all 78,247 cells have high-resolution Sentinel-2 scores.

---

## 3. Reproducible Evaluation Results (Measured via `POST /api/planetary/evaluate`)

Evaluated offline against `data/known_analogs.json` (positive analogs vs 8 humid/urban negative controls) under `image_tier = "auto"` and experimental weights $\alpha = 0.60, \beta = 0.40$:

### 3.1 Model Comparison

| Target | Mode | ROC-AUC | Avg Precision | Precision | Recall | `n_pos / n_neg` |
|---|---|---:|---:|---:|---:|---:|
| **Lunar South Pole (Moon)** | Environmental-only ($\alpha=1.0$) | 0.9500 | 0.9429 | 0.6667 | 0.8000 | 5 / 8 |
| **Lunar South Pole (Moon)** | Image-only ($\beta=1.0$) | 0.6250 | 0.5445 | 0.5000 | 0.6000 | 5 / 8 |
| **Lunar South Pole (Moon)** | **Integrated (0.60 / 0.40)** | **0.9500** | 0.9267 | **0.7143** | **1.0000** | 5 / 8 |
| **Jezero Crater (Mars)** | Environmental-only ($\alpha=1.0$) | 1.0000 | 1.0000 | 0.7500 | 1.0000 | 6 / 8 |
| **Jezero Crater (Mars)** | Image-only ($\beta=1.0$) | 0.0000 | 0.2884 | 0.2000 | 0.3333 | 6 / 8 |
| **Jezero Crater (Mars)** | **Integrated (0.60 / 0.40)** | **0.9792** | 0.9762 | **0.7500** | **1.0000** | 6 / 8 |

### 3.2 Weight Sensitivity Sweep ($\alpha$ vs Environmental Baseline)

| Target | $\alpha / \beta$ | Spearman $\rho$ vs Env | Top-5 Overlap | Top Ranked Known Site | Top Score |
|---|---|---:|---:|---|---:|
| Lunar South Pole | `1.00 / 0.00` | 1.0000 | 100% | Meteor Crater, Arizona | 0.7789 |
| Lunar South Pole | `0.80 / 0.20` | 0.9721 | 100% | Meteor Crater, Arizona | 0.7784 |
| Lunar South Pole | `0.60 / 0.40` | 0.9608 | 100% | Meteor Crater, Arizona | 0.7779 |
| Lunar South Pole | `0.40 / 0.60` | 0.8704 | 60% | Meteor Crater, Arizona | 0.7773 |
| Lunar South Pole | `0.00 / 1.00` | 0.0848 | 40% | Amazon rainforest | 0.8021 |
| Jezero Crater | `1.00 / 0.00` | 1.0000 | 100% | Mars Desert Research Station, Utah | 0.8000 |
| Jezero Crater | `0.60 / 0.40` | 0.9418 | 100% | Mars Desert Research Station, Utah | 0.7887 |
| Jezero Crater | `0.00 / 1.00` | -0.7935 | 0% | Dhaka, Bangladesh | 0.8871 |

### 3.3 Feature Ablation (Integrated ROC-AUC when Dropping One Image Feature Group)

- **Lunar South Pole:** drop `texture` = `0.9500`, drop `edge` = `0.9250`, drop `morphology` = `0.9500`, drop `frequency` = `0.9500`, drop `histogram` = `0.9500`.
- **Jezero Crater:** drop `texture` = `0.9792`, drop `edge` = `0.9583`, drop `morphology` = `0.9583`, drop `frequency` = `0.9792`, drop `histogram` = `0.9792`.

---

## 4. Scientific Interpretation & Limitations

1. **Why Image-Only Fails Alone:** Pure grayscale texture/frequency similarity on coarse global RGB imagery cannot reject vegetated or humid basins (e.g., flat river deltas or canopy textures can mimic smooth Martian plains in frequency/texture space). Environmental indicators (especially NDVI vegetation and aridity) provide the physical boundary condition; image processing adds surface-structure discrimination *within* environmentally plausible candidates.
2. **Sensor, Resolution & Illumination Mismatch:** LRO WAC (~2.66 km/px monochrome), Viking MDIM (~5.20 km/px), Blue Marble HD (~4.89 km/px), and Sentinel-2 (~150 m/px) differ in sensor physics, solar incidence angle, and projection.
3. **Candidate Circular Features:** Multi-scale LoG + circularity detection reports *candidate circular features* only—not confirmed impact craters.
4. **No Proof of Base Suitability:** Higher $S_e$, $S_i$, or $S_c$ indicates proxy resemblance of measured features, not geological equivalence or permanent-base suitability.

---

## 5. New HTTP API Reference

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/score` | Backward-compatible; now accepts `scoring_mode` (`environmental` \| `image` \| `integrated`), `alpha`, `beta`, `image_tier`, `missing_modality`, `image_weights` |
| `POST` | `/api/image/features` | Extract GLCM, LBP, Sobel/Canny edge, morphology, 2D FFT, and histogram features for a planetary target, Earth `(lat, lon)`, or uploaded image |
| `POST` | `/api/image/similarity` | Compute normalized $S_i \in [0, 1]$ + 5 component similarities + provenance + supplementary pixel metrics |
| `POST` | `/api/planetary/compare` | Side-by-side Original & Processed PNGs (Planetary & Earth), Canny, LBP, 2D FFT, Difference Map, $S_e$, $S_i$, $S_c$, and full metadata |
| `POST` | `/api/planetary/evaluate` | Reproducible ROC-AUC, Precision, Recall, Average Precision, weight sensitivity sweep, and feature ablation |
