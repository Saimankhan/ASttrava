# Astrava — Digital Image Processing (DIP) Lab Project Report & Presentation Guide

**Project Title:** Astrava: Remote-Sensing & Planetary Digital Image Processing for Moon and Mars Terrestrial Analog Discovery  
**Stack:** Python 3.12 · NumPy · SciPy (`scipy.ndimage`) · Pillow · Zarr · FastAPI · Three.js / HTML5 Canvas  
**Execution Mode:** 100% Deterministic & Offline-First (`OFFLINE=1`, zero black-box AI scoring)

---

## 1. Executive Summary & Motivation

**Astrava** is a planetary remote-sensing and geospatial image analysis platform that screens **78,247** scorable land cells on Earth (`360 × 720` global raster grid at `0.5°` resolution) against published **Moon** (Shackleton Rim, Malapert Massif, Haworth PSR, Marius Hills Skylight) and **Mars** (Jezero Crater, Gale Crater, Utopia Planitia) base-site profiles.

From a **Digital Image Processing (DIP)** perspective, the project combines:
1. **Existing production remote-sensing DIP pipelines** already powering Astrava's global screening, elevation modeling, and 3D God's Eye terrain view.
2. **A dedicated, interactive Digital Image Processing Lab (`web/dip-lab.html` + `src/compute/dip.py`)** implementing all six core modules of a university DIP syllabus—**Point/Histogram Enhancement**, **Spatial Filtering**, **Edge Detection (including multi-stage Canny)**, **Segmentation & Mathematical Morphology (including Otsu)**, **2D Frequency Domain (FFT) Filtering**, and **Planetary Landing-Hazard Segmentation**—complete with live **256-bin histograms** and quantitative **MSE, PSNR, SSIM, and Shannon Entropy** readouts.

---

## 2. Part A — Existing Digital Image Processing Techniques in Astrava

Before adding the interactive DIP Lab, Astrava's core codebase already relied on **nine foundational DIP techniques** applied to real NASA, ESA Copernicus, and AWS satellite/elevation imagery:

### 2.1 24-Bit RGB Lookup Table (LUT) Inverse Colormap Decoding
- **Where:** `src/acquire/gibs_ndvi.py` (`colour_lut()`, `decode()`)
- **Dataset:** NASA GIBS `MODIS_Terra_L3_NDVI_Monthly` (`dataset_id: gibs_modis_terra_l3_ndvi_monthly_2023`, `https://nasa-gibs.github.io/gibs-api-docs/available-visualizations/`)
- **DIP Concept:** Point-wise lookup-table (LUT) intensity inversion. GIBS serves vegetation imagery as colour-mapped 8-bit RGBA PNGs (`4320 × 2160` px). Astrava packs each pixel's `(R, G, B)` triple into a 24-bit integer key:
  $$\text{key}(x,y) = (R \ll 16) \mid (G \ll 8) \mid B$$
  and indexes a precomputed `2^24`-entry float32 LUT built from NASA's XML colormap to recover quantitative NDVI values, masking alpha-transparent pixels (`A == 0`) to `0.0`.

### 2.2 Multi-Temporal Pixel-Wise Maximum Compositing
- **Where:** `src/acquire/gibs_ndvi.py` (`annual_max()`)
- **DIP Concept:** Temporal image fusion across 12 monthly satellite scenes (`2023-01` through `2023-12`):
  $$I_{\max}(x,y) = \max_{m \in \{1,\dots,12\}} I_m(x,y)$$
  This eliminates seasonal cloud/snow gaps and ensures any pixel that greens up during the year is detected as vegetated.

### 2.3 Multi-Channel Bit-Packed Elevation Decoding (Terrarium RGB → Float64)
- **Where:** `src/compute/terrain.py` (`decode_terrarium()`)
- **Dataset:** AWS Terrain Tiles (`dataset_id: aws_terrain_tiles_terrarium`, `https://registry.opendata.aws/terrain-tiles/`)
- **DIP Concept:** Fixed-point multi-channel image decoding. Each 24-bit RGB tile encodes high-dynamic-range elevation in metres across three 8-bit channels:
  $$z(x,y) = 256 \cdot R(x,y) + G(x,y) + \frac{B(x,y)}{256} - 32768$$

### 2.4 Geometric Projection & 2D Tile Mosaicking
- **Where:** `src/acquire/sitetiles.py` (`mosaic_origin()`, `dem_mosaic()`) and `src/compute/terrain.py` (`lonlat_to_tile()`, `pixel_size_m()`)
- **Datasets:** AWS Terrain Tiles & EOxCloudless Sentinel-2 2020 (`dataset_id: eox_s2cloudless_2020_z10`, `https://s2maps.eu/`)
- **DIP Concept:** Web Mercator (`EPSG:3857`) geometric coordinate mapping and 2D spatial stitching of `4 × 4` tiles (`256 × 256` px each) into a seamless `1024 × 1024` px local mosaic (~150 m/px at the equator), accounting for latitude-dependent ground sampling distance:
  $$\Delta s(\phi) = \frac{C_{\oplus} \cos(\phi)}{2^z \cdot 256}$$

### 2.5 Spatial Block-Averaging (Anti-Aliased Downsampling)
- **Where:** `src/compute/terrain.py` (`block_mean()`)
- **DIP Concept:** Non-overlapping `k × k` spatial box decimation used to resample fine grids cleanly onto the `0.5°` global raster (`360 × 720`) without aliasing.

### 2.6 First-Order Spatial Derivatives (Central-Difference Gradient for Slope & Aspect)
- **Where:** `src/compute/terrain.py` (`slope_degrees()`, `display_slopes()`)
- **DIP Concept:** Finite-difference gradient estimation on 2D elevation images:
  $$\frac{\partial z}{\partial x} \approx \frac{z(x+1,y) - z(x-1,y)}{2 \Delta s}, \quad \frac{\partial z}{\partial y} \approx \frac{z(x,y+1) - z(x,y-1)}{2 \Delta s}$$
  $$\text{slope}(x,y) = \arctan\!\left(\sqrt{\left(\frac{\partial z}{\partial x}\right)^2 + \left(\frac{\partial z}{\partial y}\right)^2}\right)$$
  Used directly to classify rover trafficability (`slope < 15°`) and landing hazards.

### 2.7 Lambertian Photometric Illumination (Hillshading)
- **Where:** `src/compute/terrain.py` (`hillshade()`)
- **DIP Concept:** Photometric reflectance rendering from surface normals (slope $\alpha$, aspect $\beta$) and directional solar light (zenith $z = 90^\circ - \text{altitude}$, azimuth $\phi$):
  $$S(x,y) = \mathrm{clip}\bigl(\cos z \cos \alpha + \sin z \sin \alpha \cos(\phi - \beta),\; 0,\; 1\bigr)$$
  In Astrava's God's Eye view, setting altitude to `1.5°` simulates Lunar South Pole grazing shadows.

### 2.8 Local Texture / Surface Roughness via RMS Windowing
- **Where:** `src/acquire/build_predictor_stack.py`
- **DIP Concept:** Neighborhood statistical texture extraction—computing the root-mean-square (RMS) height deviation within a ~28 km spatial window to quantify rocky terrain roughness.

### 2.9 Multi-Layer Pixel-Wise Geospatial Raster Fusion
- **Where:** `src/compute/similarity.py` (`compute_similarity()`)
- **DIP Concept:** Co-registered 9-band raster fusion (`360 × 720 × 9` Zarr cube) via a weighted geometric mean:
  $$\mathrm{score}(x,y) = \prod_{k=1}^{9} s_k(x,y)^{w_k / \sum_j w_j}$$
  Because it is a geometric mean, any band with $s_k = 0$ acts as a hard multiplicative veto mask (e.g., dense vegetation vetoes a cell regardless of terrain slope).

---

## 3. Part B — Implemented Digital Image Processing Lab Tasks

To provide a complete, interactive academic demonstration for the DIP Lab, we implemented:
- **Compute Engine:** `src/compute/dip.py` (deterministic NumPy + SciPy + Pillow)
- **REST API:** `GET /api/dip/sources`, `GET /api/dip/operations`, `POST /api/dip/process` in `src/api/main.py`
- **Interactive Web Workspace:** `web/dip-lab.html`, `web/dip-lab.css`, `web/dip-lab.js`
- **Automated Test Suite:** `tests/test_dip.py`

### 3.1 Supported Offline Image Sources
1. **Cached Sentinel-2 Satellite Mosaics** (`cache/sitetiles/s2/10/`) — 7 real analog sites (including Karakoram, Qaidam Basin, Sahara/Hoggar, Tibesti, Western Desert, Ustyurt, Iranian Plateau).
2. **Cached Terrarium DEM Elevation Rasters** (`cache/sitetiles/dem/10/`) — decoded elevation images for the same 7 sites.
3. **Planetary Basemap Mosaics** (`web/assets/moon.jpg`, `mars.jpg`, `earth.jpg`) — LRO WAC Moon, Viking MDIM 2.1 Mars, NASA Blue Marble Earth.
4. **Global NASA Predictor Rasters** (`cache/predictors.zarr`) — Elevation, Slope, Roughness, MODIS NDVI, MODIS LST Diurnal Swing, NASA POWER Precipitation.
5. **Live Custom Image Upload** — supports any PNG/JPEG/WebP image uploaded during the presentation.

### 3.2 Six Implemented DIP Syllabus Modules (28 Operations)

| Module | Operations Implemented | Core Mathematical Formulation |
|---|---|---|
| **1. Point & Histogram** | Luminance Grayscale, Negative, Percentile Contrast Stretch, Gamma Correction, Log Transform, Histogram Equalization | $Y = 0.299R + 0.587G + 0.114B$; $s = 255(r/255)^\gamma$; $s_k = \text{round}(255 \sum_{j=0}^k p_r(r_j))$ |
| **2. Spatial Filters** | Box Blur, Gaussian Smoothing, Median Filter (non-linear), Laplacian Sharpening, Unsharp Masking | $g = f - c \nabla^2 f$; $g = f + k(f - G_\sigma * f)$ |
| **3. Edge Detection** | Sobel, Prewitt, Laplacian of Gaussian (LoG), **Full Multi-Stage Canny** (Gaussian → Sobel → 4-sector NMS → Double Threshold → Hysteresis) | $\|\nabla I\| = \sqrt{G_x^2 + G_y^2}$, $\theta = \text{atan2}(G_y, G_x)$ |
| **4. Segmentation & Morphology** | Global Threshold, **Otsu's Automatic Threshold**, Binary Erosion, Dilation, Opening, Closing, Grayscale Morphological Gradient | $T^* = \arg\max_t [\omega_0(t)\omega_1(t)(\mu_0(t)-\mu_1(t))^2]$; $A \circ B = (A \ominus B) \oplus B$ |
| **5. Frequency Domain (2D FFT)** | 2D FFT Log Magnitude Spectrum, Ideal LPF/HPF, Gaussian LPF/HPF, Butterworth LPF/HPF | $S(u,v) = \log(1 + \|F(u,v)\|)$; $H_{\text{BLPF}}(u,v) = \frac{1}{1 + (D/D_0)^{2n}}$ |
| **6. Planetary DIP Pipelines** | **Landing Hazard Segmentation**, Pseudocolor Thermal Mapping, Low-Sun Photometric Hillshading | $\text{Hazard} = \text{Close}(\text{Open}(\|\nabla I\| \ge T_{\text{haz}}))$ → Green (safe) / Red (hazard) + exact Safe Area % |

### 3.3 Quantitative Image Quality & Statistical Metrics
Every processed output automatically computes and displays:
- **256-bin Luminance Histograms** (Original vs Processed overlaid on HTML5 Canvas)
- **Mean Intensity ($\mu$)**, **Standard Deviation ($\sigma$)**, **RMS Contrast ($\sigma / 255$)**
- **Shannon Entropy ($H = -\sum_i p_i \log_2 p_i$ in bits)** — measures information content/spread
- **MSE** (Mean Squared Error) and **PSNR** ($10 \log_{10}(255^2 / \text{MSE})$ in dB)
- **SSIM** (Windowed Structural Similarity Index, Wang et al. 2004, Gaussian window $\sigma = 1.5$)
- **Task-Specific Scientific Readouts:** Optimal Otsu threshold $T^*$, Canny edge density %, Safe Landing Area %, Hazard Area %, FFT cutoff radius $D_0$.

---

## 4. Part C — Live Presentation Guide for Your Teacher (6-Minute Demo)

### Step 0: Start the App Offline (Before Entering the Lab)
```powershell
$env:OFFLINE = "1"
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000/** (Home) and **http://127.0.0.1:8000/dip-lab.html** (DIP Lab).

### Step 1 (1 min): Introduce Astrava & Existing Remote-Sensing DIP
- Start on `finder.html`, show the 3D globe and click a top-ranked site (e.g., Karakoram for Lunar South Pole), then open **God's Eye**.
- **Explain to your teacher:** *"Behind the scenes, Astrava is already a full remote-sensing image processing pipeline: it decodes NASA MODIS NDVI PNGs via a 24-bit RGB LUT, unpacks AWS Terrarium 24-bit RGB elevation tiles into metres, stitches 4×4 Web Mercator mosaics, computes finite-difference gradients for rover slope limits, and renders Lambertian hillshading at 1.5° lunar sun angle."*

### Step 2 (4 mins): Live Walkthrough in **DIP Lab** (`dip-lab.html`)
Click the **6 Quick Demo Presets** in the left sidebar one by one (and toggle **Split Wipe** mode to impress!):
1. **Histogram Equalization (Sentinel-2 Satellite):** Show the before/after histogram spreading across `[0, 255]` and note the change in contrast and entropy.
2. **Canny Crater Edges (Moon LRO Mosaic):** Explain the 5 stages implemented from scratch (Gaussian → Sobel → Non-Maximum Suppression → Double Threshold → Hysteresis) and slide `sigma` live.
3. **Otsu + Morphological Opening (Terrain DEM):** Show how Otsu automatically computes optimal $T^*$ without manual tuning, and how Opening removes isolated speckles while preserving terrain structure.
4. **2D FFT Butterworth Low-Pass Filter:** Show all three panels simultaneously (**Original | Filtered | 2D FFT Log Magnitude Spectrum**). Switch to **Ideal LPF** and lower $D_0$ to demonstrate **Gibbs ringing**, then switch to **Gaussian/Butterworth LPF** to show ringing elimination!
5. **Landing Hazard Segmentation (Astrava Domain Pipeline):** Show the full multi-step DIP pipeline (Gaussian → Sobel gradient → Threshold → Morphological Opening + Closing → Green/Red overlay) with live **Safe Landing Area %** readout.
6. **Lunar Low-Sun Hillshade (3°):** Drag sun altitude down to `2°–3°` to show long crater/ridge shadows matching Lunar South Pole illumination.
- **Bonus:** Click **"Upload Custom Image…"** and let your teacher pick any test image from your laptop to prove it works live on arbitrary inputs!

### Step 3 (1 min): Verification & Engineering Discipline
- Mention that all DIP math is deterministic Python/NumPy/SciPy in `src/compute/dip.py`, verified by automated unit & API tests (`pytest tests/test_dip.py`), and works 100% offline with full dataset provenance (`dataset_id` & `source_url`).

---

## 5. Expected Teacher Viva Questions & Concise Answers

1. **Q: Why does Ideal Low-Pass Filtering cause ringing artifacts, and how did you fix it?**  
   *A:* A sharp circular cutoff in the frequency domain corresponds to a `sinc`-like oscillating kernel (Bessel $J_1$) in the spatial domain, causing Gibbs ringing near edges. Switching to a **Gaussian LPF** or low-order **Butterworth LPF** smooths the frequency transition and eliminates ringing—which we can demonstrate live in the Frequency tab.
2. **Q: Why use Median Filtering instead of Gaussian Blur for salt-and-pepper noise?**  
   *A:* Gaussian blur is a linear weighted average, so extreme 0/255 impulse pixels smear into neighbors and blur edges. Median filtering is a non-linear order-statistic filter that rejects isolated outliers while preserving sharp ridge and crater edges.
3. **Q: How does Otsu's method pick the threshold automatically?**  
   *A:* It evaluates every candidate threshold $t \in [0, 255]$ on the normalized histogram and selects $T^*$ that maximizes the between-class variance $\sigma_B^2(t) = \omega_0(t)\omega_1(t)(\mu_0(t) - \mu_1(t))^2$, equivalently minimizing within-class variance.
4. **Q: Why report SSIM alongside PSNR and MSE?**  
   *A:* MSE and PSNR measure pixel-wise squared error, which correlates poorly with human visual perception (e.g., a small global brightness shift gives bad PSNR even though structure is intact). **SSIM** compares local luminance, contrast, and structural correlation over Gaussian windows.
5. **Q: How does Canny improve on plain Sobel edge detection?**  
   *A:* Sobel produces thick, noisy gradient ridges. Canny adds Gaussian pre-smoothing, **Non-Maximum Suppression** (thinning edges to 1-pixel width along the gradient normal), and **Double-Threshold Hysteresis** (keeping weak edges only when connected to strong edges).
