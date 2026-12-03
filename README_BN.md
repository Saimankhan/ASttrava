# Astrava — প্রজেক্ট ডকুমেন্টেশন ও ডিজিটাল ইমেজ প্রসেসিং (DIP) ল্যাব গাইড (বাংলা)

**প্রজেক্টের শিরোনাম:** **Astrava** — চাঁদ (Moon) ও মঙ্গল গ্রহের (Mars) স্থায়ী বেস সাইটের সাথে সামঞ্জস্যপূর্ণ পৃথিবীর অ্যানালগ (Earth Analog) স্থান নির্ণয় এবং রিমোট-সেন্সিং **ডিজিটাল ইমেজ প্রসেসিং (DIP)** প্ল্যাটফর্ম।

**প্রযুক্তি (Tech Stack):** Python 3.12 · NumPy · SciPy (`scipy.ndimage`) · Pillow · Zarr · FastAPI · Uvicorn · Vanilla JavaScript · Three.js (WebGL) · HTML5 Canvas

**মূল নীতি:** সম্পূর্ণ **অফলাইন-ফার্স্ট (`OFFLINE=1`)** এবং **ডিটারমিনিস্টিক (Deterministic)** গাণিতিক গণনা (`src/compute/`) — কোনো ব্ল্যাক-বক্স AI বা অনুমাননির্ভর স্কোরিং নেই। প্রতিটি ডেটার সাথে `dataset_id` এবং `source_url` সংযুক্ত।

---

## সূচিপত্র

1. [প্রজেক্টের পরিচিতি ও উদ্দেশ্য](#১-প্রজেক্টের-পরিচিতি-ও-উদ্দেশ্য)
2. [সিস্টেম আর্কিটেকচার](#২-সিস্টেম-আর্কিটেকচার)
3. [প্রজেক্টে পূর্ব থেকে বাস্তবায়িত (Existing) কাজসমূহ](#৩-প্রজেক্টে-পূর্ব-থেকে-বাস্তবায়িত-existing-কাজসমূহ)
4. [পূর্বের কাজের মধ্যে ব্যবহৃত ৯টি ডিজিটাল ইমেজ প্রসেসিং (DIP) কৌশল](#৪-পূর্বের-কাজের-মধ্যে-ব্যবহৃত-৯টি-ডিজিটাল-ইমেজ-প্রসেসিং-dip-কৌশল)
5. [নতুনভাবে বাস্তবায়িত ডিজিটাল ইমেজ প্রসেসিং (DIP) ল্যাব](#৫-নতুনভাবে-বাস্তবায়িত-ডিজিটাল-ইমেজ-প্রসেসিং-dip-ল্যাব)
   - [৬টি সিলেবাস মডিউল ও ২৮টি অপারেশন](#৫১-৬টি-সিলেবাস-মডিউল-ও-২৮টি-অপারেশন)
   - [কোয়ান্টিটেটিভ ইমেজ কোয়ালিটি মেট্রিক্স (IQA)](#৫২-কোয়ান্টিটেটিভ-ইমেজ-কোয়ালিটি-মেট্রিক্স-iqa)
   - [অফলাইন ইমেজ সোর্স ও কাস্টম ইমেজ আপলোড](#৫৩-অফলাইন-ইমেজ-সোর্স-ও-কাস্টম-ইমেজ-আপলোড)
   - [ইন্টারঅ্যাক্টিভ DIP ল্যাব ওয়েব ইন্টারফেস](#৫৪-ইন্টারঅ্যাক্টিভ-dip-ল্যাব-ওয়েব-ইন্টারফেস)
6. [HTTP API এন্ডপয়েন্টের তালিকা](#৬-http-api-এন্ডপয়েন্টের-তালিকা)
7. [ডেটাসেট ও সোর্স প্রোভেন্যান্স (Provenance)](#৭-ডেটাসেট-ও-সোর্স-প্রোভেন্যান্স-provenance)
8. [রিপোজিটরি ফাইল কাঠামো](#৮-রিপোজিটরি-ফাইল-কাঠামো)
9. [প্রজেক্ট চালানোর ও টেস্ট করার নিয়ম](#৯-প্রজেক্ট-চালানোর-ও-টেস্ট-করার-নিয়ম)
10. [শিক্ষকের সামনে লাইভ প্রেজেন্টেশন গাইড](#১০-শিক্ষকের-সামনে-লাইভ-প্রেজেন্টেশন-গাইড)

---

## ১. প্রজেক্টের পরিচিতি ও উদ্দেশ্য

চাঁদ (Artemis মিশন) এবং মঙ্গল গ্রহে (Mars মিশন) রোভার, ড্রিল, হ্যাবিট্যাট ও নেভিগেশন সিস্টেম পাঠানোর আগে পৃথিবীর অনুরূপ চরম পরিবেশে (Terrestrial Analog Sites) সেগুলো পরীক্ষা করা অত্যন্ত জরুরি। কিন্তু সাধারণত বিজ্ঞানীরা হাতেগোনা কয়েকটি পরিচিত জায়গার (যেমন: Atacama Desert, Devon Island) ওপর নির্ভর করেন।

**Astrava** এই সমস্যার সমাধান করে ওপেন NASA, ESA Copernicus এবং AWS জিওস্পেশিয়াল ও স্যাটেলাইট ডেটা ব্যবহার করে:
- পৃথিবীর মোট **৭৮,২৪৭টি** স্থলভাগ সেল (`360 × 720` গ্রিড, `0.5°` রেজোলিউশন, নিরক্ষরেখায় ~৫৫ কিমি) স্বয়ংক্রিয়ভাবে স্কোর করে।
- চাঁদ ও মঙ্গলের **৭টি নির্ধারিত টার্গেট সাইটের** সাথে তুলনা করে সেরা পৃথিবী-অ্যানালগগুলোকে **3D গ্লোবে** র‍্যাঙ্ক করে।
- **God's Eye 3D** ভিউতে নির্বাচিত স্থানের প্রকৃত উচ্চতা (DEM) ও Sentinel-2 স্যাটেলাইট ইমেজ দিয়ে ত্রিমাত্রিক ভূপ্রকৃতি ও রোভার রুট (Traverse) বিশ্লেষণ করে।
- এবং নতুনভাবে সংযুক্ত **Digital Image Processing (DIP) Lab**-এর মাধ্যমে এই স্যাটেলাইট ইমেজ, DEM রাস্টার, চাঁদ-মঙ্গলের মোজাইক কিংবা যেকোনো আপলোড করা ছবির ওপর সরাসরি **২৮টি DIP অ্যালগরিদম** রিয়েল-টাইমে প্রয়োগ, হিস্টোগ্রাম বিশ্লেষণ এবং গাণিতিক মান (PSNR, SSIM, MSE, Entropy) পরিমাপ করে।

---

## ২. সিস্টেম আর্কিটেকচার

```
১. প্ল্যানেটারি টার্গেট প্রোফাইল (data/targets.json)
   চাঁদ ও মঙ্গলের ৭টি সাইটের বৈজ্ঞানিক বৈশিষ্ট্য ও উৎস (source_url)
                                  ▼
২. আর্থ ডেটা ও ইমেজ স্ট্যাক (cache/predictors.zarr + cache/sitetiles/)
   NASA POWER · GIBS MODIS NDVI · MODIS LST · AWS Terrarium DEM · GLiM · Sentinel-2
                                  ▼
৩. ডিটারমিনিস্টিক কম্পিউট ইঞ্জিন (src/compute/)
   similarity.py · terrain.py · traverse.py · validation.py · qualification.py · dip.py
                                  ▼
৪. FastAPI ব্যাকএন্ড + ওয়েব ফ্রন্টএন্ড (src/api/main.py + web/)
   Home · Finder (3D Globe) · God's Eye 3D · Learn · DIP Lab (dip-lab.html)
```

---

## ৩. প্রজেক্টে পূর্ব থেকে বাস্তবায়িত (Existing) কাজসমূহ

| মডিউল / ফিচার | বিবরণ | প্রধান ফাইল |
|---|---|---|
| **৭টি প্ল্যানেটারি টার্গেট প্রোফাইল** | **চাঁদ:** Shackleton Rim, Malapert Massif, Haworth Cold Trap, Marius Hills Lava-Tube Skylight। **মঙ্গল:** Jezero Crater, Gale Crater, Utopia Planitia Ice-Rich Ground। এছাড়া কাস্টম টার্গেট প্রোফাইল তৈরি করা যায়। | `data/targets.json` |
| **গ্লোবাল স্ক্রিনিং ও স্কোরিং ইঞ্জিন** | ৯টি পরিবেশগত ও ভূপ্রাকৃতিক সূচকের (বৃষ্টিপাত, NDVI উদ্ভিদ, বার্ষিক ও দৈনিক তাপমাত্রার পার্থক্য, ঢাল/Slope, রুক্ষতা/Roughness, গড় তাপমাত্রা, উচ্চতা, ব্যাসাল্টিক আগ্নেয় শিলা) ওপর ভিত্তি করে **Weighted Geometric Mean** স্কোরিং। | `src/compute/similarity.py` |
| **3D গ্লোব ও নভেলটি (Novelty) বিশ্লেষণ** | Three.js ভিত্তিক ইন্টারঅ্যাক্টিভ 3D পৃথিবী, র‍্যাঙ্কড টপ সাইট লিস্ট, এবং ১৬টি পরিচিত অ্যানালগ সাইটের (`data/known_analogs.json`) সাথে তুলনা করে `known`, `near_known` ও `new` চিহ্নিতকরণ। | `web/globe.js`, `web/app.js` |
| **ভ্যালিডেশন ও রোবাস্টনেস** | পরিচিত অ্যানালগ বনাম নেগেটিভ কন্ট্রোল (যেমন আমাজন ও কঙ্গো রেইনফরেস্ট) দিয়ে **ROC-AUC** ভ্যালিডেশন, Leave-one-out বিশ্লেষণ এবং Monte Carlo স্থিতিশীলতা যাচাই। | `src/compute/validation.py`, `src/compute/robustness.py` |
| **God's Eye 3D টেরেইন ভিউ** | AWS Terrarium DEM (~150m/px) থেকে 3D মেশ তৈরি, Sentinel-2 স্যাটেলাইট ইমেজ ড্র্যাপিং, **১.৫° লুনার লো-সান (Lunar Low-Sun)** আলোকসজ্জা এবং স্লোপ স্ট্যাটিসটিক্স। | `web/godseye.js`, `src/compute/terrain.py` |
| **রোভার ট্র্যাভার্স (EVA Route) প্ল্যানিং** | ৮টি পর্যন্ত ওয়েপয়েন্ট দিয়ে রোভারের পথ পরিকল্পনা, এলিভেশন প্রোফাইল, >১৫° বিপজ্জনক ঢাল চিহ্নিতকরণ, Tobler ওয়াকিং টাইম এবং GeoJSON/HTML ডসিয়ার এক্সপোর্ট। | `src/compute/traverse.py` |
| **হার্ডওয়্যার টেস্ট রেডিনেস** | প্রতিটি সাইটে ড্রিল, লো-সান নেভিগেশন, স্পেসস্যুট ও রোভার পরীক্ষার উপযোগিতা (TRL 5–6) যাচাই। | `src/compute/qualification.py` |
| **Learn পেজ ও গাইডেড ট্যুর** | চাঁদ ও মঙ্গলের দিন-রাতের তাপমাত্রা সিমুলেটর, অ্যাপোলো ট্রেনিং সাইট, এবং ইন্টারঅ্যাক্টিভ কুইজ। | `web/learn.html`, `web/learn.js` |

---

## ৪. পূর্বের কাজের মধ্যে ব্যবহৃত ৯টি ডিজিটাল ইমেজ প্রসেসিং (DIP) কৌশল

অ্যাস্ট্রাভা প্রজেক্টের মূল কোডবেসেই আগে থেকেই বাস্তব স্যাটেলাইট ও এলিভেশন ছবির ওপর **৯টি গুরুত্বপূর্ণ DIP কৌশল** ব্যবহৃত হচ্ছিল:

1. **২৪-বিট RGB লুকআপ টেবিল (LUT) ইনভার্স কালারম্যাপ ডিকোডিং (`src/acquire/gibs_ndvi.py`):**  
   NASA GIBS থেকে প্রাপ্ত রঙিন `MODIS_Terra_L3_NDVI_Monthly` PNG ছবির (`4320 × 2160`) প্রতিটি পিক্সেলের `(R, G, B)` মানকে ২৪-বিট কী-তে রূপান্তর করে $\text{key} = (R \ll 16) \mid (G \ll 8) \mid B$ এবং $2^{24}$ সাইজের LUT দিয়ে আসল NDVI মান পুনরুদ্ধার করা হয়।
2. **মাল্টি-টেম্পোরাল ম্যাক্সিমাম ভ্যালু কম্পোজিটিং (`src/acquire/gibs_ndvi.py`):**  
   বছরের ১২টি মাসের স্যাটেলাইট ইমেজের প্রতিটি পিক্সেলে $I_{\max}(x,y) = \max_{m=1..12} I_m(x,y)$ নিয়ে মেঘ ও তুষারের ফাঁকা অংশ দূর করা হয়।
3. **বিট-প্যাকড মাল্টি-চ্যানেল এলিভেশন ডিকোডিং (`src/compute/terrain.py`):**  
   AWS Terrarium-এর ২৪-বিট RGB PNG ইমেজ থেকে মিটার এককে উচ্চতা বের করা হয়:
   $$z(x,y) = 256 \cdot R(x,y) + G(x,y) + \frac{B(x,y)}{256} - 32768$$
4. **জ্যামিতিক প্রজেকশন ও 2D টাইল মোজাইকিং (`src/acquire/sitetiles.py`):**  
   Web Mercator (`EPSG:3857`) কো-অর্ডিনেটে `4 × 4` টি (`256 × 256`) টাইল জোড়া লাগিয়ে `1024 × 1024` পিক্সেলের নিরবচ্ছিন্ন স্যাটেলাইট ও DEM মোজাইক তৈরি করা হয়।
5. **অ্যান্টি-অ্যালাইজড স্পেশিয়াল ডাউনস্যাম্পলিং (`src/compute/terrain.py` — `block_mean()`):**  
   উচ্চ-রেজোলিউশন গ্রিডকে `k × k` ব্লকে গড় করে `0.5°` (`360 × 720`) গ্লোবাল রাস্টারে রূপান্তর।
6. **ফার্স্ট-অর্ডার স্পেশিয়াল ডেরিভেটিভ / সেন্ট্রাল-ডিফারেন্স গ্রেডিয়েন্ট (`src/compute/terrain.py` — `slope_degrees()`):**  
   $\partial z / \partial x$ এবং $\partial z / \partial y$ নির্ণয় করে প্রতিটি পিক্সেলের ঢাল (Slope) ও দিক (Aspect) বের করা হয়, যা রোভারের চলাচলের যোগ্যতা (`slope < 15°`) নির্ধারণ করে।
7. **ল্যাম্বার্টিয়ান ফটোমেট্রিক হিলশেডিং (`src/compute/terrain.py` — `hillshade()`):**  
   সারফেস নরমাল ও সূর্যের কোণ ব্যবহার করে বাস্তবসম্মত আলো-ছায়া রেন্ডারিং:
   $$S = \mathrm{clip}\bigl(\cos z \cos \alpha + \sin z \sin \alpha \cos(\phi - \beta),\; 0,\; 1\bigr)$$
8. **লোকাল টেক্সচার / RMS সারফেস রাফনেস (`src/acquire/build_predictor_stack.py`):**  
   ~২৮ কিমি স্পেশিয়াল উইন্ডোর মধ্যে উচ্চতার Root-Mean-Square (RMS) বিচ্যুতি নির্ণয়।
9. **মাল্টি-লেয়ার পিক্সেল-ওয়াইজ রাস্টার ফিউশন (`src/compute/similarity.py`):**  
   ৯টি কো-রেজিস্টার্ড `360 × 720` রাস্টার লেয়ারকে Weighted Geometric Mean সূত্রের মাধ্যমে একত্রিত করা:
   $$\mathrm{score}(x,y) = \prod_{k=1}^{9} s_k(x,y)^{w_k / \sum_j w_j}$$

---

## ৫. নতুনভাবে বাস্তবায়িত ডিজিটাল ইমেজ প্রসেসিং (DIP) ল্যাব

বিশ্ববিদ্যালয়ের **Digital Image Processing (DIP) Lab** কোর্সের সম্পূর্ণ সিলেবাস কভার করার জন্য প্রজেক্টে একটি পূর্ণাঙ্গ, ডিটারমিনিস্টিক এবং ইন্টারঅ্যাক্টিভ **DIP Lab** যুক্ত করা হয়েছে।

- **কম্পিউট ইঞ্জিন:** `src/compute/dip.py`
- **API এন্ডপয়েন্ট:** `src/api/main.py` (`/api/dip/sources`, `/api/dip/operations`, `/api/dip/process`)
- **ওয়েব ইন্টারফেস:** `web/dip-lab.html`, `web/dip-lab.css`, `web/dip-lab.js`
- **অটোমেটেড টেস্ট স্যুট:** `tests/test_dip.py` (মোট **৩৭টি টেস্ট পাস**)

### ৫.১ ৬টি সিলেবাস মডিউল ও ২৮টি অপারেশন

| মডিউল (Category) | বাস্তবায়িত অপারেশনসমূহ | মূল গাণিতিক সূত্র ও কাজ |
|---|---|---|
| **১. Point Processing & Histogram** | Luminance Grayscale, Image Negative, Contrast Stretching, Gamma (Power-Law) Transform, Log Transform, Histogram Equalization | $Y = 0.299R + 0.587G + 0.114B$; $s = 255 - r$; $s = 255(r/255)^\gamma$; CDF ম্যাপিং দিয়ে হিস্টোগ্রাম সমতাকরণ |
| **২. Spatial Filtering** | Box (Mean) Blur, Gaussian Smoothing, Median Filter (Non-Linear), Laplacian Sharpening, Unsharp Masking | কনভল্যুশন ও নন-লিনিয়ার ফিল্টারিং ($g = f - c \nabla^2 f$, $g = f + k(f - G_\sigma * f)$) |
| **৩. Edge Detection & Gradients** | Sobel, Prewitt, Laplacian of Gaussian (LoG), **পূর্ণাঙ্গ ৫-ধাপের Canny Edge Detector** | Gaussian → Sobel $\|\nabla I\|, \theta$ → 4-direction Non-Maximum Suppression → Double Threshold → Hysteresis Edge Tracking |
| **৪. Segmentation & Morphology** | Global Binary Threshold, **Otsu's Automatic Threshold**, Erosion, Dilation, Opening, Closing, Grayscale Morphological Gradient | Otsu: $T^* = \arg\max_t [\omega_0\omega_1(\mu_0 - \mu_1)^2]$; Opening $(A \ominus B) \oplus B$; Closing $(A \oplus B) \ominus B$ |
| **৫. Frequency Domain (2D FFT)** | 2D FFT Log Magnitude Spectrum, Ideal LPF/HPF, Gaussian LPF/HPF, Butterworth LPF/HPF | $S(u,v) = \log(1 + \|F(u,v)\|)$; Butterworth: $H(u,v) = \frac{1}{1 + (D/D_0)^{2n}}$; Ideal বনাম Gaussian-এ **Gibbs Ringing** তুলনা |
| **৬. Planetary DIP Pipelines** | **Landing Hazard Segmentation**, Pseudocolor Thermal Mapping, Low-Sun Photometric Hillshade | Sobel ঢাল → থ্রেশহোল্ড → Morphological Opening + Closing → নিরাপদ ল্যান্ডিং জোন (সবুজ) বনাম বিপজ্জনক ঢাল (লাল) ও সঠিক **Safe Area %** নির্ণয় |

### ৫.২ কোয়ান্টিটেটিভ ইমেজ কোয়ালিটি মেট্রিক্স (IQA)

প্রতিটি অপারেশন চালানোর পর নিচের গাণিতিক মেট্রিক্সগুলো স্বয়ংক্রিয়ভাবে গণনা ও প্রদর্শন করা হয়:
- **২৫৬-বিন লুমিন্যান্স হিস্টোগ্রাম (Before vs After):** HTML5 Canvas-এ মূল ও প্রসেসড ছবির হিস্টোগ্রাম একসাথে ওভারলে।
- **MSE (Mean Squared Error)** এবং **PSNR (Peak Signal-to-Noise Ratio, dB):** $10 \log_{10}(255^2 / \text{MSE})$।
- **Windowed SSIM (Structural Similarity Index, Wang et al. 2004):** গাউসিয়ান উইন্ডো ($\sigma = 1.5$) ব্যবহার করে স্ট্রাকচারাল মিল পরিমাপ।
- **Shannon Entropy (bits):** $H = -\sum p_i \log_2 p_i$ (ছবির তথ্য-সমৃদ্ধি)।
- **Mean Intensity, Standard Deviation, RMS Contrast** এবং অপারেশন-ভিত্তিক বিশেষ মান (যেমন: **Otsu Optimal $T^*$**, **Canny Edge Density %**, **Safe Landing Area %**, **Hazard Area %**, **FFT Cutoff $D_0$**)।

### ৫.৩ অফলাইন ইমেজ সোর্স ও কাস্টম ইমেজ আপলোড

কোনো ইন্টারনেট ছাড়াই নিচের সব ছবি নিয়ে কাজ করা যায়:
1. **৭টি ক্যাশড Sentinel-2 স্যাটেলাইট সাইট মোজাইক** (`cache/sitetiles/s2/10/`) — Karakoram, Qaidam Basin, Sahara/Hoggar, Tibesti, Western Desert, Ustyurt, Iranian Plateau।
2. **৭টি ক্যাশড AWS Terrarium DEM এলিভেশন রাস্টার** (`cache/sitetiles/dem/10/`)।
3. **প্ল্যানেটারি মোজাইক:** Moon (LRO WAC), Mars (Viking MDIM 2.1), Earth (NASA Blue Marble)।
4. **৬টি গ্লোবাল NASA প্রেডিক্টর রাস্টার** (`cache/predictors.zarr`): Elevation, Slope, Roughness, MODIS NDVI, MODIS LST Diurnal Swing, Precipitation।
5. **Upload Custom Image:** প্রেজেন্টেশনের সময় শিক্ষক বা শিক্ষার্থী নিজের ল্যাপটপ থেকে যেকোনো PNG/JPEG ছবি আপলোড করে সাথে সাথেই টেস্ট করতে পারবেন।

### ৫.৪ ইন্টারঅ্যাক্টিভ DIP ল্যাব ওয়েব ইন্টারফেস

- **Side-by-Side** এবং **Split Wipe (Drag-to-Compare)** ভিউ মোড।
- রিয়েল-টাইম **প্যারামিটার স্লাইডার** ($\gamma$, $\sigma$, kernel size, Canny threshold, FFT cutoff $D_0$, sun altitude ইত্যাদি)।
- **৬টি ওয়ান-ক্লিক Quick Demo Preset** (প্রেজেন্টেশনের সময় দ্রুত দেখানোর জন্য)।
- প্রতিটি অপারেশনের **গাণিতিক সূত্র (Formula)** ও সংক্ষিপ্ত ব্যাখ্যা স্ক্রিনেই দেখানো হয়।
- **Download PNG** বাটন (ল্যাব রিপোর্টের স্ক্রিনশট/আউটপুট সংরক্ষণের জন্য)।

---

## ৬. HTTP API এন্ডপয়েন্টের তালিকা

| মেথড | পাথ (Endpoint) | কাজ |
|---|---|---|
| `GET` | `/api/health` | সার্ভার স্ট্যাটাস, অফলাইন মোড, গ্রিড সাইজ (`360 × 720`), মোট সেল (`78,247`) |
| `POST` | `/api/score` | নির্বাচিত টার্গেটের জন্য পৃথিবীর সব সেল স্কোর ও র‍্যাঙ্কিং |
| `GET` | `/api/validation` | পরিচিত অ্যানালগ বনাম কন্ট্রোল সাইটে ROC-AUC ভ্যালিডেশন |
| `GET` | `/api/site3d` | God's Eye 3D-এর জন্য DEM হাইটম্যাপ ও টেরেইন স্ট্যাটিসটিক্স |
| `POST` | `/api/traverse` | রোভার রুটের (২–৮ ওয়েপয়েন্ট) এলিভেশন, ঢাল ও সময় বিশ্লেষণ |
| `GET` | `/api/qualification` | হার্ডওয়্যার ফিল্ড-টেস্ট উপযোগিতা (TRL 5–6) |
| `GET` | `/api/sources` | সমস্ত ডেটাসেটের `dataset_id` এবং `source_url` |
| `GET` | **`/api/dip/sources`** | DIP ল্যাবের জন্য সব অফলাইন স্যাটেলাইট/DEM/প্ল্যানেটারি সোর্সের তালিকা |
| `GET` | **`/api/dip/operations`** | ৬টি ক্যাটাগরি, ২৮টি DIP অপারেশন, প্যারামিটার স্কিমা ও গাণিতিক সূত্র |
| `POST` | **`/api/dip/process`** | নির্দিষ্ট DIP অপারেশন চালিয়ে Original PNG, Processed PNG, FFT Spectrum, Histogram এবং Metrics রিটার্ন করে |

---

## ৭. ডেটাসেট ও সোর্স প্রোভেন্যান্স (Provenance)

| ডেটাসেট | সংস্থা / উৎস | ব্যবহার | লিংক (`source_url`) |
|---|---|---|---|
| NASA POWER MERRA-2 | NASA LaRC | বৃষ্টিপাত, বার্ষিক ও গড় তাপমাত্রা | https://power.larc.nasa.gov/ |
| MODIS Terra L3 NDVI | NASA GIBS | উদ্ভিদ আচ্ছাদন (২৪-বিট LUT ডিকোডিং) | https://nasa-gibs.github.io/gibs-api-docs/ |
| MODIS Terra LST (2000–2020) | LP DAAC / Zenodo | দিন-রাতের তাপমাত্রার পার্থক্য | https://doi.org/10.5281/zenodo.6458406 |
| AWS Terrain Tiles (Terrarium) | AWS Open Data | DEM উচ্চতা, ঢাল, রাফনেস, God's Eye 3D | https://registry.opendata.aws/terrain-tiles/ |
| EOxCloudless Sentinel-2 2020 | ESA Copernicus / EOX | স্যাটেলাইট ইমেজ ও DIP ল্যাব ইনপুট | https://s2maps.eu/ |
| Global Lithological Map (GLiM) | Hartmann & Moosdorf | ব্যাসাল্টিক আগ্নেয় শিলা (Lava Tube) | https://doi.org/10.1594/PANGAEA.788537 |
| LRO WAC / Viking MDIM 2.1 | NASA Moon & Mars Trek | চাঁদ ও মঙ্গলের গ্লোবাল মোজাইক | https://trek.nasa.gov/moon/ |

---

## ৮. রিপোজিটরি ফাইল কাঠামো

```text
terra-nova/
├── src/
│   ├── acquire/          # NASA POWER, GIBS NDVI, AWS Terrarium, Sentinel-2, GLiM ক্যাশিং
│   ├── compute/
│   │   ├── dip.py        # নতুন: ২৮টি DIP অপারেশন, Canny, Otsu, 2D FFT, SSIM/PSNR/Entropy
│   │   ├── similarity.py # ৯-লেয়ার Weighted Geometric Mean স্কোরিং
│   │   ├── terrain.py    # Terrarium ডিকোডিং, কেন্দ্রীয়-পার্থক্য ঢাল, হিলশেডিং
│   │   ├── traverse.py   # রোভার রুট ও হ্যাজার্ড বিশ্লেষণ
│   │   ├── validation.py # ROC-AUC ভ্যালিডেশন
│   │   └── qualification.py # হার্ডওয়্যার টেস্ট রেডিনেস
│   └── api/main.py       # FastAPI ব্যাকএন্ড (মূল API + /api/dip/* এন্ডপয়েন্ট)
├── web/
│   ├── index.html        # হোম পেজ
│   ├── finder.html       # 3D গ্লোব ও God's Eye ভিউ
│   ├── learn.html        # চাঁদ ও মঙ্গল লার্নিং পেজ
│   ├── dip-lab.html      # নতুন: ইন্টারঅ্যাক্টিভ DIP ল্যাব UI
│   ├── dip-lab.css       # নতুন: Astrava Frontier ডার্ক থিম স্টাইল
│   └── dip-lab.js        # নতুন: হিস্টোগ্রাম ক্যানভাস, Split Wipe, প্রিসেট ও API ক্লায়েন্ট
├── cache/                # অফলাইন ডেটা (predictors.zarr, sitetiles/s2, sitetiles/dem)
├── data/                 # targets.json, normalization.json, known_analogs.json
├── tests/
│   └── test_dip.py       # নতুন: ৩৭টি DIP ইউনিট ও API টেস্ট
├── docs/
│   └── DIP_LAB_REPORT.md # ইংরেজি একাডেমিক DIP ল্যাব রিপোর্ট ও ভাইভা গাইড
└── README_BN.md          # এই বাংলা ডকুমেন্টেশন
```

---

## ৯. প্রজেক্ট চালানোর ও টেস্ট করার নিয়ম

### সার্ভার চালু করা (Windows PowerShell — সম্পূর্ণ অফলাইন মোড)
```powershell
$env:OFFLINE = "1"
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

ব্রাউজারে ওপেন করুন:
- **হোম পেজ:** http://127.0.0.1:8000/
- **ফাইন্ডার (3D গ্লোব ও God's Eye):** http://127.0.0.1:8000/finder.html
- **ডিজিটাল ইমেজ প্রসেসিং ল্যাব (DIP Lab):** http://127.0.0.1:8000/dip-lab.html
- **API ডকুমেন্টেশন (Swagger):** http://127.0.0.1:8000/docs

### টেস্ট ও লিন্ট চালানো
```powershell
# DIP ল্যাবের ৩৭টি টেস্ট চালানো
.venv\Scripts\python.exe -m pytest tests/test_dip.py -q --basetemp .pytest-tmp

# কোড কোয়ালিটি (Ruff Lint) যাচাই
.venv\Scripts\python.exe -m ruff check src/compute/dip.py src/api/main.py tests/test_dip.py
```

---

## ১০. শিক্ষকের সামনে লাইভ প্রেজেন্টেশন গাইড

1. **শুরুতে (১ মিনিট):** `finder.html` খুলে 3D গ্লোব এবং একটি সাইটের **God's Eye 3D** দেখান। ব্যাখ্যা করুন যে এই প্ল্যাটফর্মের ব্যাকএন্ডে আগে থেকেই ৯টি রিমোট-সেন্সিং DIP টেকনিক (২৪-বিট NDVI LUT ডিকোডিং, Terrarium RGB এলিভেশন ডিকোডিং, ঢালের স্পেশিয়াল ডেরিভেটিভ, ল্যাম্বার্টিয়ান হিলশেডিং, 2D মোজাইকিং) কাজ করছে।
2. **DIP Lab ডেমো (৪ মিনিট):** উপরের মেনু থেকে **DIP Lab** (`dip-lab.html`) ওপেন করে বাম পাশের **৬টি Quick Demo Presets** একে একে চালান এবং **Split Wipe** স্লাইডার টেনে আগে-পরের পার্থক্য দেখান:
   - **Preset 1 (Histogram Equalization):** Sentinel-2 স্যাটেলাইট ইমেজে হিস্টোগ্রাম ছড়িয়ে পড়া ও কনট্রাস্ট বৃদ্ধি।
   - **Preset 2 (Canny Crater Edges):** চাঁদের LRO মোজাইকে নিজস্ব ৫-ধাপের Canny অ্যালগরিদম।
   - **Preset 3 (Otsu + Morphological Opening):** DEM ছবিতে স্বয়ংক্রিয় থ্রেশহোল্ড $T^*$ ও নয়েজ রিমুভাল।
   - **Preset 4 (2D FFT Butterworth LPF):** Original + Filtered + 2D FFT Log Magnitude Spectrum একসাথে দেখানো; পাশাপাশি **Ideal LPF**-এ Gibbs Ringing এবং **Gaussian/Butterworth**-এ তা দূর হওয়া প্রমাণ করা।
   - **Preset 5 (Landing Hazard Segmentation):** সবুজ (নিরাপদ) বনাম লাল (বিপজ্জনক ঢাল) সেগমেন্টেশন ও সঠিক **Safe Area %**।
   - **Preset 6 (Lunar Low-Sun Hillshade 3°):** চাঁদের দক্ষিণ মেরুর মতো দীর্ঘ ছায়া সিমুলেশন।
3. **বোনাস (১ মিনিট):** **Upload Custom Image…** বাটনে ক্লিক করে শিক্ষকের পছন্দের যেকোনো ছবি আপলোড করে লাইভ প্রসেস করে দেখান।
