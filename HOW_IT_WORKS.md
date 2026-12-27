# How ShadowSense AI Works (A Plain-English End-to-End Guide)

**ShadowSense AI** is a software tool that looks at **Sentinel-2 satellite photos of Earth** and colors every pixel into one of four everyday categories:
1. **Clear ground or water** (unblocked land, lakes, rivers, oceans)
2. **Thick cloud** (dense bright white clouds)
3. **Thin cloud** (wispy haze where you can partly see underneath)
4. **Cloud shadow** (dark patches on Earth caused by a cloud blocking sunlight)

Wait — why is finding cloud shadows hard, and why does this project exist? Let’s walk through the entire system from start to finish in plain terms.

---

## 1. The Everyday Problem We Are Solving

Imagine taking a photo of a park from an airplane on a partly cloudy day:
- A **shadow on green grass** looks dark.
- A **deep lake, dark forest, wet soil, or mountain shade** *also* looks dark.

If a computer looks **only at pixel color/brightness**, it gets confused!
- If it mistakenly calls a real **lake** a "cloud shadow," scientists delete valid water data (discarding real lakes and floods).
- If it misses a real **cloud shadow on land**, brightness numbers stay corrupted, messing up crop health, forest, or flood measurements.

**ShadowSense AI's core idea:** Instead of looking *only* at how dark a pixel looks, combine what a visual AI thinks it sees with **basic sunlight geometry**: *where should the shadow fall based on where the clouds are and where the Sun is shining from?*

> **Important boundary:** ShadowSense **finds** clouds and shadows so analysts know which pixels are obscured. It does *not* try to digitally "paint out" or erase clouds to guess what is hidden underneath.

---

## 2. Step-by-Step: How the System Works End to End

Everything flows through five clear stages:

```text
[1. Satellite Data & Checks]
          │
          ▼
[2. AI Eyes (Spectral U-Net)] ──────► Guesses: Clear / Thick Cloud / Thin Cloud / Shadow
          │                                       │
          │                                       ▼
          │                       [3. Sunlight Physics Engine]
          │                         Uses Sun angle + possible cloud heights (0.5–8 km)
          │                         to project where shadows SHOULD fall, PLUS
          │                         computes "Spatial Support" (can we see the cloud?)
          │                                       │
          └───────────────────┬───────────────────┘
                              ▼
             [4. Safe Smart Merger (ShadowFusion)]
               Adjusts ONLY the shadow guess when geometry is valid & cloud source is visible.
               Falls back cleanly to step [2] whenever angles are missing or clouds are outside!
                              │
                              ▼
             [5. Maps, Accuracy Checks, API & Web Dashboard]
               Saves GeoTIFF maps, measures water mistakes, serves FastAPI & Streamlit UI.
```

Let’s look at each step in simple detail.

---

### Stage 1: Preparing Clean Satellite Photos & Preventing "Cheating" (`src/shadowsense/data/`)

A Sentinel-2 satellite camera sees more than normal red-green-blue (`RGB`) phone cameras. We feed the model **6 specific light channels ("bands")**:
- **Blue, Green, Red** (`B02, B03, B04`): What human eyes see.
- **Near-Infrared (`B08`) & two Shortwave-Infrared bands (`B11, B12`)**: Infrared light helps tell real water (which absorbs infrared almost completely) apart from shadowed land (which still reflects some infrared).

Before any AI training happens, our data pipeline (`cloudsen12.py`, `loader.py`, `registry.py`, `audit.py`) acts like a strict inspector:
1. **Fixes image borders:** Some benchmark tiles (`CloudSEN12+`) pad `509×509` tiles out to `512×512` with artificial `0`s at the edges. Without cropping those out, `0` looks like "clear pixel," so we read `real_proj_shape` and remove padding.
2. **Marks bad pixels as `IGNORE (255)`:** Missing or corrupted scanner pixels ("nodata") are excluded from training and scoring.
3. **Stops data leakage ("no studying with the exam sheet"):** If two photos came from the same geographic location (`roi_id`), the same satellite overpass (`acquisition_id`), overlapping ground coordinates, or had identical file checksums (`sha256`), we strictly forbid putting one in **Train** and one in **Test**.
4. **Records everything:** All approved files and hashes go into a local database (`registry.db`) and a verified Parquet catalog (`manifests/`). We also keep independent **ESA WorldCover water maps** purely to test how often the model confuses clear lakes/rivers for shadows.

---

### Stage 2: "AI Eyes" — Spectral U-Net (`src/shadowsense/models/unet.py`)

First, a convolutional neural network (**U-Net**) looks at the 6 light bands of an image patch and produces 4 scores for every pixel:
- How likely is this pixel **Clear**?
- How likely is it **Thick Cloud**?
- How likely is it **Thin Cloud**?
- How likely is it **Cloud Shadow**?

By itself, this U-Net is baseline **`B1_unet`**. It works anywhere (even with zero weather/sun metadata), because it only needs pixel colors.

---

### Stage 3: Sunlight Physics & the "Keyhole" Problem (`src/shadowsense/geometry/projection.py`)

Hold a cloud 5 kilometers above Earth when the Sun is 60° away from straight overhead:
$$\text{Shadow shift} = 5{,}000\,\text{m} \times \tan(60^\circ) \approx 8{,}660\,\text{m} \approx \mathbf{866\text{ pixels}}$$

Notice two real-world catches that make simple shadow math tricky:
1. **We do not know how high the cloud is:** Is it at 1 km or 7 km? So instead of guessing a single height, we sweep across **16 plausible heights** (`0.5 km` to `8.0 km`, every `0.5 km`) and shift the U-Net's cloud prediction away from the Sun (using exact CRS-aware map direction and **zero wrap-around** so clouds on the left edge never wrap onto the right edge!). Taking the running maximum gives a blurry "candidate shadow zone" (`prior`), computed in a streaming loop so even huge `2,000×2,000`-pixel scenes take **91.55 MiB** peak RAM instead of **503.54 MiB**.
2. **The Keyhole Problem (Off-Patch Clouds):** A standard `509×509` training patch is only `5.09 km` wide. If the shadow shifts `8.66 km`, the cloud casting that shadow is **outside the photo frame**!
   - If you blindly delete every dark pixel not explained by an in-frame cloud (what naive hard-filtering does), you delete real shadows cast from clouds outside the crop!
   - So ShadowSense also computes **`support` (Spatial Support)** at every pixel: *"Out of the 16 candidate cloud heights, what fraction actually look inside our photo rather than off the edge?"*
   - At `60°` sun angle, a tiny `256×256` crop sees the cloud source only **6.15%** of the time, a `509×509` crop sees it **15.21%** of the time, and a wide `2,000×2,000` (`20×20 km`) scene sees it **68.99%** of the time.

---

### Stage 4: Safe Combining — `ShadowFusion` & Honest Scientific Controls (`src/shadowsense/models/fusion.py`)

Now we want to combine Step 2 (Spectral U-Net) and Step 3 (Physics Prior + Support) safely:
- We freeze the Stage-1 Spectral U-Net (`B1`) and attach a tiny **8-channel residual helper (`ShadowFusion`)** that sees: `[4 baseline scores, prior, support, NIR infrared band, valid-angle flag]`.
- **Safety guarantee #1 (Zero-initialized):** On day one, the helper's final layer weights are `0`, so it predicts *identically* to `B1`. It can only nudge the **shadow score** where useful.
- **Safety guarantee #2 (Exact Fallback):** Wherever Sun angles are missing/invalid (`available == 0`) OR the source cloud lies off the edge (`support == 0`), a hard guard (`torch.where`) ignores the physics branch completely and returns the exact `B1` spectral prediction — immune even to `NaN` values.

To make sure we don't fool ourselves into thinking "physics helped" when really *extra neural network parameters* or *just knowing image borders (`support`)* helped, we built strict **A/B scientific controls**:
- **`B0_sen2cor_scl`**: Sentinel-2's official built-in operational product mask (benchmark with zero dataset leakage).
- **`B1_unet`**: Pure pixel-color AI (no physics).
- **`B3_hard_geometry`**: Keeps baseline predictions, but strongly penalizes shadows outside the geometric prior *only* where `support > 0`.
- **`B4_soft_residual`**: Full ShadowSense AI (`ShadowFusion` using real cloud projection + `support`).
- **`B5_zero_prior` & `B5_support_only`**: Same-sized `ShadowFusion` brains, *without* real cloud projection (testing if extra capacity or `support` alone explains any gain!).
- **`B6_wrong_azimuth` & `B6_shuffled_cloud`**: Feeds **wrong** physics (Sun flipped 180°, or clouds randomly scrambled) — if `B4` doesn't beat `B6`, directional physics isn't helping!

---

### Stage 5: Real Outputs, Testing & User Tools (`scripts/`, `api/`, `dashboard/`)

Once trained, **one shared Python engine** (`src/shadowsense/inference.py`) powers everything:
- **Command-Line Export (`scripts/export.py` & `scripts/demo.py`):** Outputs aligned GeoTIFF shadow masks and probability maps (matching real GPS coordinates), checksums, and metrics.
- **Local Web API (`api/app.py` via FastAPI):** Lets other software request masks via `/predict` and safely fetch registered outputs via `/artifacts/{id}` (blocking arbitrary file access outside `artifacts/`).
- **Visual Inspection Dashboard (`dashboard/app.py` via Streamlit):** Shows RGB photo, Predicted Mask, Geometry Prior, Spatial Support map, Error map, Shadow IoU, and Clear-Water Retention side by side.

---

## 3. What Did Our Real Experiments Actually Show? (Honest Results)

We ran controlled experiments on curated **CloudSEN12+** Sentinel-2 Level-2A subsets (`509×509` tiles across 50 regions and wide `2,000×2,000` scenes across 26 regions), scored with the exact 4×4 clear-water retention formula (`%` of true cloud-free water kept clear rather than misclassified as shadow or cloud):

1. **Sentinel-2's standard built-in mask (`B0_sen2cor_scl`) misses most shadows:** On our locked test regions, Sen2Cor preserves clear water well (**98.41%** on `509×509`, **96.71%** on `2,000×2,000` after excluding `SCL=0/1` invalid codes), but catches only **19.3%** of shadows (`IoU = 0.183`) on `509×509` and **0.6%** (`IoU = 0.006`) on `2,000×2,000` (4 of 6 test scenes predict zero shadow pixels).
2. **A pure spectral U-Net (`B1`) wipes out most clear water on small patches:** Weighted U-Net (`B1`) catches **63–70%** of test shadows at `25%` labels, but falsely labels roughly **84.0%** of clear test water pixels as shadow — retaining only **7.69%** of clear water on test (and **0.47%** on validation)!
3. **Support-aware hard filtering (`B3_hard_geometry`) protects lakes & rivers better than simple threshold tuning:** Checking geometric consistency *only where the cloud source fits in-bounds (`support > 0`)* lifts clear-water retention from **7.69% → 34.12%** (`+26.4` pts) on test and **0.47% → 54.10%** (`+53.6` pts) on validation while slightly improving `B1` shadow IoU (`0.235` vs `0.229` test; `0.340` vs `0.289` val). Critically, raising `B1`'s confidence threshold to match `B3`'s recall still leaves `B1` far worse on water, and `B3` also beats wrong-sun and shuffled-cloud controls — proving real spatial-direction filtering.
4. **Wide `2,000×2,000` scenes + out-of-fold (`OOF`) training reveal single-scene overfitting, and directional learned fusion is not yet proven:**
   - On `509×509` crops where Stage-1 `B1` had memorized the training patches, `ShadowFusion` (`B4`) barely modified `B1` logits and changed `0.02–1.14%` of pixels.
   - Switching to `2,000×2,000` scenes with 3-fold OOF training predictions and strict validation-based model selection (`selection_split="val"`) raises validation IoU from `0.679` (`B1`) to `0.787` (`509 px` source, `71.9%` clear-water retention vs `64.6%` `B1`), and reaches `0.443` vs `0.334` (`B1`) on the `6` locked test scenes at `509 px` (`p = 0.684`). However, test clear-water retention is `N/A` because all `6` central `256×256` test windows contain `0` cloud-free clear water pixels, `B4` collapses to `0.011` at `2,000 px` while `B6_shuffled_cloud` hits `0.363`, and leave-one-scene-out analysis shows `ROI_15476` drives most of the `509 px` gain.
   - **Crucial honest finding:** Negative controls (`B5_support_only`, `B6_shuffled_cloud`, `B6_block_shuffled`) match `B4` within bootstrap uncertainty (`p >= 0.196` test, `p >= 0.736` val). Scaling up to more large scenes on GPU is needed before claiming learned directional alignment (`B4`).
