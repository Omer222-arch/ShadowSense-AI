# ShadowSense AI — Complete Technical, Research & Project Evaluation Dossier

> **Purpose of this document:** A single, self-contained technical reference containing every architectural specification, mathematical formulation, dataset provenance record, hyperparameter table, measured validation/test table, statistical test, code/security invariant, and reproduction command needed both for **writing a research paper** and for **evaluating the entire engineering & scientific project end to end**.  
> **Codebase verified on:** 2026-12-26 (`pytest -v`: `30 passed, 0 failed`; `docs/shadowsense_water_audit.py`: `6 tests OK`; MIT License, Python `>=3.11,<3.14`).

---

## 1. Research Framing, Scope Boundary & Literature Novelty Gate

### 1.1 Problem Statement & Operational Harm Model
In optical Sentinel-2 Earth observation imagery, **cloud shadows** share low visible and near-infrared reflectance with naturally dark surfaces (permanent inland/coastal water, shadowed terrain, dark bare soil). Pixel-wise semantic segmentation networks frequently misclassify dark surface pixels as cloud shadow or miss valid shadows:
- **False-positive shadow over clear water** discards usable water observations, measured directly via exact 4×4 water-confusion retention `clear_water_retention = m[CLEAR, CLEAR] / m[CLEAR].sum()` (`water_shadow_proxy` is retained strictly as legacy diagnostic context) on an independent ESA WorldCover `lc10 == 80` water mask.
- **False-negative missed shadow on land** leaves atmospherically darkened pixels unflagged, corrupting downstream vegetation, albedo, or change-detection measurements.

### 1.2 Explicit Task Definition & Scope Boundary
- **Semantic classes (`src/shadowsense/data/loader.py`):** 4 valid target classes plus 1 explicit evaluation-exclusion mask value:
  - `CLEAR = 0`
  - `THICK_CLOUD = 1`
  - `THIN_CLOUD = 2`
  - `SHADOW = 3`
  - `IGNORE = 255` (nodata, missing sensor pixels, out-of-range labels)
- **Scope boundary:** ShadowSense performs **obscured-observation segmentation**, **not** image reconstruction/cloud removal. Clear-water retention (`lc10 == 80`) measures false-shadow avoidance over water and is not claimed as proof of improved downstream water mapping until evaluated on an end-to-end water workflow.

### 1.3 Core Research Questions (`RQ1–RQ3`)
- **RQ1 (Context & Spatial Support):** At `25%` labeled training ROIs (`nested_train_groups`), does support-aware solar cloud-shadow projection (`B4_soft_residual`) improve pooled shadow IoU over both a capacity-matched zero-prior control (`B5_zero_prior`) and a spatial-support-only control (`B5_support_only`)?
- **RQ2 (Water & Held-Out Generalization):** Do gains persist over permanent water (`E05`, measured via `clear_water_retention` and `water_fp_rate`) and across held-out regions (`E08`)?
- **RQ3 (Incomplete Context & Safe Fallback):** Does support-aware soft residual fusion (`B4`) preserve recall better than hard geometric filtering (`B3_hard_geometry`) when clouds casting shadows lie outside patch bounds (`support == 0`) or solar angles are invalid/missing (`available == 0`)?

### 1.4 15-Source Literature Position & Replication Declaration (`research/literature_matrix.md`)
| # | Reference / Resource | Role | Key Boundary / Distinction from ShadowSense |
| :--- | :--- | :--- | :--- |
| 01 | **Gbodjo et al. (2026)**, *RSE* 334, 115205 | Self-supervised learning | §§3.3 & 6.1 train MoCo/DeepCluster on **13 Sentinel-2 Level-1C** bands on CloudSEN12 and explicitly note SSL underperforms on shadows vs. clouds, suggesting physical reasoning. |
| 02 | **NASA IMPACT Fmask 5** | Hybrid reference | Combines learned cloud detection with geometric shadow reasoning (`B0`); establishes prior art for hybrid physics+ML masking. |
| 03 | **DiffShadow-AI** | Geometry & learning | Differentiable shadow projection + cloud height estimation on VIIRS imagery. |
| 04 | **Ray casting w/ probability refinement** | Sentinel-2 geometry | Height-search ray casting and probabilistic shadow refinement. |
| 05 | **TIP method** | Projection geometry | Incorporates both viewing and solar angles (highlights parallax sensitivity vs. near-nadir assumptions). |
| 06 | **Aybar et al. (2022) — CloudSEN12** | Original benchmark | Global `509×509` semantic labels (`high`, `scribble`, `unlabeled`), solar metadata, and ROI IDs. |
| 07 | **Aybar et al. (2024) — CloudSEN12+** | Multi-scale context | Adds curated high-quality `2,000×2,000` scenes (`real_proj_shape = 2000`) enabling `256` vs `509` vs `2,000` source-window studies. |
| 08 | **TACO release card (`tacofoundation/cloudsen12`)** | Data contract | Documents bottom/right zero-padding (`509→512`, `2000→2048`), `real_proj_shape`, and L2A solar field names (`s2_mean_solar_azimuth_angle`, `s2_mean_solar_zenith_angle`). |
| 09 | **CloudS2Mask (2024)** | Learned reference | Pretrained Sentinel-2 cloud/shadow benchmark comparator (must audit shared CloudSEN12+ geography). |
| 10 | **Global Swin-Unet** | Learned reference | Transformer benchmark; deferred until fair controlled U-Net baselines stabilize. |
| 11 | **HLS Swin-Unet** | Product transfer | Trained on surface reflectance / HLS rather than Sentinel-2 L2A. |
| 12 | **Colombia mining study** | Regional application | Sentinel-2 shadow geometry under rugged terrain; motivates terrain/relief stratification. |
| 13 | **MSCloudCAM** | Context & attention | Multi-scale spatial context comparator against explicit geometric priors. |
| 14 | **s2cloudless workflow** | Rule-based comparator | Community GEE rule-based projection + dark-pixel workflow. |
| 15 | **ESA WorldCover (`lc10` v100)** | Independent subgroup | Permanent water (`class 80`) mask from `cloudsen12-extra` used **only** for `E05` water-FP/retention auditing (never as training labels). |

**Replication vs. Adaptation Declaration:** Gbodjo et al. (2026) evaluated **13 Level-1C bands** using balanced accuracy; ShadowSense adapts to **6 Level-2A bands** aligned to `10 m` and measures **pooled shadow IoU, Dice, precision, recall, and `clear_water_retention`** with ROI-cluster bootstrap. Scores are never equated directly across products or metrics.

---

## 2. System Architecture & Module-by-Module Specification

```text
data/ GeoTIFFs + Parquet Manifest + SQLite Registry (loader.py, cloudsen12.py, registry.py)
        │  [Strict ROI, Acquisition, SHA-256 & Same-CRS BBox Isolation]
        ▼
Stage-1 Backbone: 6-Band UNet / ResNet18UNet (unet.py) ──► baseline_logits (B, 4, H, W)
        │                                                       │
        │                                                       ▼  cloud_prob = P(thick) + P(thin)
        │                              Physics Projection Engine (projection.py)
        │                                • No-wrap zero-padded shifts across K heights
        │                                • Bounded-memory streaming O(H*W): prior & support
        │                                • Exact validation: az in [0,360), zen in [0,80), h > 0
        └───────────────────────┬───────────────────────────────┘
                                ▼
             Support-Aware Fusion & Controls (fusion.py)
               • 8-channel ShadowFusion (zero-initialized delta head)
               • NaN-safe torch.where: exact B1 logits when available==0 OR support==0
               • Variants: B1, B2, B3, B4, B5_zero_prior, B5_support_only, B6_wrong_az, B6_shuffled
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
CLI Evaluation (evaluate.py)  Shared Inference (inference.py)  FastAPI & Streamlit (api/, dashboard/)
• ROI-cluster bootstrap       • GeoTIFF + SHA-256 metadata     • Path confinement under root dirs
• E05 clear-water retention   • Artifact registry index        • Explicit partial-context / fallback UI
```

### 2.1 Data Ingestion, Padding, Normalization & Registry (`src/shadowsense/data/`)
1. **Band Schema & Resampling (`loader.py`, `cloudsen12.py`):**
   - Canonical 6-band order: `EXPECTED_BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")`.
   - Exact CloudSEN12+ 0-based channel indices (`get_cloudsen12_band_indices`):
     - `cloudsen12-l2a` (14 bands): `(1, 2, 3, 7, 10, 11)`.
     - `cloudsen12-l1c` (13 bands): `(1, 2, 3, 7, 11, 12)`.
   - `reproject_to_grid`: continuous `Resampling.bilinear` for reflectance bands; nearest-neighbor masks; requires non-null metric/projected CRS.
   - `extract_cloudsen12_patch_arrays`: slices `[:crop_h, :crop_w]` using `real_shape` (`509` or `2000`) with matching `rasterio.windows.Window(0, 0, crop_w, crop_h)` + `src.window_transform(...)` to strip CloudSEN12+ bottom/right zero-padding before label mapping. Empirical raw GeoTIFF inspection (`tacofoundation:cloudsen12-l2a` & `cloudsen12-extra`) confirmed `512×512 → 509×509` (`3,063` zero px = right `3` cols + bottom `3` rows) and `2,048×2,048 → 2,000×2,000` (`194,304` zero px = right `48` cols + bottom `48` rows) with identical `src.transform` across imagery, `lc10`, and `cloudmask_sen2cor` and `0` padding pixels remaining after top-left slicing. Maps raw CloudSEN12 codes `{0: CLEAR, 1: THICK_CLOUD, 2: THIN_CLOUD, 3: SHADOW, 99: IGNORE, 255: IGNORE}`, marks nodata (`65535` or non-finite pixels) as `IGNORE = 255`, and derives `lc10 == 80` binary water mask (`255` on invalid pixels).
   - **Train-only radiometric normalization (`compute_channel_stats`, `normalize_bands`):** Divides valid pixels by `radiometric_scale = 10000.0`, computes per-band `(mean, std)` across training patches only, standardizes `(x / scale - mean) / std`, and sets invalid pixels to `0.0`.
2. **Manifest Integrity, ROI Nesting & SQLite Registry (`registry.py`, `scripts/audit.py`):**
   - Required Parquet columns: `patch_id, roi_id, split, image_uri, label_uri, crs, transform, shape, sun_azimuth, sun_zenith, sun_angle_valid, sha256`.
   - `verify_split_integrity` rejects: duplicate `patch_id`, invalid split names outside `{train, val, test}`, malformed SHA-256 hex digests (requires 64 lowercase hex chars), any `roi_id` spanning >1 split, any `acquisition_id` spanning >1 split, and any duplicate raster `sha256` across splits.
   - `audit_manifest` (`scripts/audit.py`) additionally verifies: on-disk SHA-256 file checksums, identical `(crs|transform|shape)` cross-split collisions, **cross-split WGS84 (`EPSG:4326`) footprint bounding-box spatial intersection** via `rasterio.warp.transform_bounds` (catching spatial overlaps even across adjacent UTM zones), `valid_angle_rate`, per-class pixel counts, `per_split_counts`, and deterministic `nested_train_budgets`.
   - `nested_train_groups(df, fraction, seed)`: permutes unique training `roi_id`s with `np.random.default_rng(seed)` and keeps `max(1, ceil(N_rois * fraction))`, guaranteeing `10% ⊂ 25% ⊂ 50% ⊂ 100%` for any fixed seed.
   - SQLite `ExperimentRegistry` enforces `PRAGMA foreign_keys = ON`, `roi(id, split CHECK)`, `patch(id, roi_id REFERENCES roi(id), image_uri, sha256 CHECK length=64)`, and `run(id, config_hash, model_hash, status, manifest_hash, artifact_uri)` plus `Manifest` & `Run` SHA-256 linkage.

### 2.2 Physics Projection & Spatial Support Engine (`src/shadowsense/geometry/projection.py`)
1. **Solar Displacement Equations (`compute_displacement_pixels`):**
   - Given solar azimuth $\phi_s \in [0^\circ, 360^\circ)$, solar zenith $\theta_s \in [0^\circ, 80^\circ)$, candidate cloud height $h > 0\text{ m}$ (`DEFAULT_HEIGHTS_M = (500, 1000, ..., 8000)` m, $K = 16$), horizontal shadow travel distance is:
     $$d = h \tan(\theta_s)$$
   - Shadow casts away from the illumination source:
     $$\Delta\text{East} = -d \sin(\phi_s), \qquad \Delta\text{North} = -d \cos(\phi_s)$$
   - On a north-up grid with pixel spacing $(\Delta y, \Delta x)$ (`_parse_pixel_spacing` supporting non-square pixels):
     $$\Delta r = \text{round}\!\left(\frac{d \cos(\phi_s)}{\Delta y}\right), \qquad \Delta c = \text{round}\!\left(\frac{-d \sin(\phi_s)}{\Delta x}\right)$$
   - When a georeferenced `Affine` `transform` (`a, b, d, e`) is supplied (`det = a*e - b*d != 0`), inverse linear mapping transforms $(\Delta\text{East}, \Delta\text{North})$ directly into rotated/skewed grid `(dc, dr)`. `prior_from_transform` explicitly rejects geographic degree CRSs.
2. **No-Wrap Boundary Translation (`shift`) & Bounded-Memory Streaming (`prior_with_support`):**
   - `shift(a, dr, dc)` allocates an array of zeros and copies strictly overlapping source/destination slices; pixels outside bounds remain `0.0` (never wraps via `np.roll`).
   - `_shift_accumulate_max_and_support` and `_shift_accumulate_weighted_and_support` update two float32 buffers (`prior_acc`, `support_acc`) in-place in $O(H \cdot W)$ memory instead of materializing an $O(K \cdot H \cdot W)$ stack:
     - Aggregation modes (`combine`): `"max"` (running maximum envelope), `"mean"` (uniform $\frac{1}{K}$ weights), or `"weighted"` (default Gaussian height prior centered at $3{,}000\text{ m}$, $\sigma = 2{,}500\text{ m}$).
     - Spatial support map $s(r, c) \in [0, 1]$: fraction of the $K$ candidate cloud source coordinates falling inside `valid_mask` (or image extent).
   - `prior_batch`: catches `ValueError` on missing/NaN/out-of-range solar angles per batch element and sets `prior=0, support=0, available=0`.
   - `shuffle_cloud_map`: deterministic flat-array permutation using `np.random.default_rng(seed)` for `B6_shuffled_cloud`.

### 2.3 Neural Architecture, `ShadowFusion`, Variants & Masked Loss (`src/shadowsense/models/`)
1. **Backbone Architectures (`unet.py`):**
   - `UNet(in_channels=6, num_classes=4, base_channels=32)`: 4-stage encoder-decoder (`32 → 64 → 128 → 256` channels, reflect-padded to multiple of `8`, bilinear/ConvTranspose2d upsampling): **`1,927,972` parameters**.
   - `ResNet18UNet(in_channels=6, num_classes=4, base_channels=32)`: Residual encoder + U-Net decoder: **`3,549,796` parameters**.
2. **Support-Aware Residual Module (`ShadowFusion` in `fusion.py`):**
   - **Parameter count:** **`1,185` parameters** (`Conv2d(8, 16, 3, padding=1) -> ReLU -> Conv2d(16, 1, 1)`). Total `B4_soft_residual` (`UNet` + `ShadowFusion`) parameters: **`1,929,157`** (`+0.061%` over `B1`).
   - **8-channel input tensor:** `[baseline_logits (4 ch), prior (1 ch), support (1 ch), nir (1 ch, B08), available (1 ch)]`.
   - **Zero initialization:** `delta[-1].weight` and `delta[-1].bias` initialized to exact `0.0` so untrained `ShadowFusion` reproduces `baseline_logits` identically.
   - **NaN-safe exact per-pixel fallback:**
     ```python
     active_mask = (available > 0.5) & (support > 0.0)
     # torch.nan_to_num sanitizes inactive branches before Conv2d
     adjusted_shadow = torch.where(active_mask, logits[:, 3:4] + correction, logits[:, 3:4])
     ```
     Modifies **only channel `3` (`shadow`)**; channels `0..2` (`clear`, `thick_cloud`, `thin_cloud`) remain identical to `baseline_logits`.
   - **Supported `MODEL_VARIANTS` (8 variants):**
     1. `B1_unet`: Spectral baseline only.
     2. `B2_ssl_unet`: Spectral U-Net initialized via `verify_and_load_ssl_encoder`.
     3. `B3_hard_geometry`: Subtract `hard_mask_penalty = 1e4` from `shadow` logit where `(prior <= 0.1) & (available > 0.5) & (support > 0.0)`.
     4. `B4_soft_residual`: Full `ShadowFusion` with true geometric `prior` and `support`.
     5. `B5_zero_prior`: Equal-capacity `ShadowFusion` with `prior = 0` and `support = 1`.
     6. `B5_support_only`: Equal-capacity `ShadowFusion` with `prior = 0` and real per-pixel `support`.
     7. `B6_wrong_azimuth`: Reverses `sun_azimuth` by `+180.0° mod 360` before computing `prior` & `support`.
     8. `B6_shuffled_cloud`: Permutes `cloud_prob` spatially via `shuffle_cloud_map` before projecting.
3. **Masked Loss & Class Weighting (`losses.py`):**
   - `compute_class_weights`: Inverse-frequency weights computed strictly over **training targets** excluding `IGNORE=255`, clipped to `[0.1, 10.0]` and normalized to mean `1.0`.
   - `MaskedSegmentationLoss`: Weighted cross-entropy (`ignore_index=255`) plus optional macro soft Dice over valid pixels (`target != 255`) for classes present in the batch (`dice_weight = 0.0` in unweighted configs, `0.5` in weighted `w05` and 2k OOF runs).
4. **SSL Checkpoint Gate (`ssl.py`):**
   - `verify_and_load_ssl_encoder` requires dict keys `"ssl_meta"` and `"encoder_state_dict"`, exact `bands == ("B02", "B03", "B04", "B08", "B11", "B12")`, `radiometric_scale == 10000.0`, rejects `"imagenet"`, and verifies non-empty parameter overlap before loading.

### 2.4 Evaluation Metrics & Statistical Protocol (`src/shadowsense/evaluation/`)
1. **Pixel-Pooled Confusion Accumulation (`metrics.py`):**
   - Accumulates `4×4` confusion matrix globally and per `roi_id` over pixels satisfying `(target != 255) & (0 <= target < 4) & (0 <= pred < 4)`.
   - Reports: `shadow_iou`, `shadow_dice`, `shadow_precision`, `shadow_recall`, `miou` (mean over classes with ground-truth pixels), `accuracy`, `valid_pixels`, `shadow_tp`, `shadow_fp`, `shadow_fn`.
   - **Exact 4×4 water subgroup metrics (`water_confusion_4x4`, `compute_water_report` in `metrics.py`, matching `docs/shadowsense_water_audit.py`):** Computed over valid pixels inside ESA WorldCover `lc10 == 80` (`target != 255`; `pred` outside `{0,1,2,3}` counted in `invalid_predictions`, excluded from `valid_pixels` & 4×4 totals):
     $$\text{clear\_water\_retention} = \frac{m_{\text{CLEAR}, \text{CLEAR}}}{\sum_j m_{\text{CLEAR}, j}}, \qquad \text{clear\_water\_lost\_to\_shadow} = \frac{m_{\text{CLEAR}, \text{SHADOW}}}{\sum_j m_{\text{CLEAR}, j}}, \qquad \text{clear\_water\_lost\_to\_cloud} = \frac{m_{\text{CLEAR}, \text{THICK}} + m_{\text{CLEAR}, \text{THIN}}}{\sum_j m_{\text{CLEAR}, j}}$$
     Returns `None` whenever `reference_clear_water == 0` (no reference clear water present in the evaluated pixels). Retains `shadow_false_positive_rate_on_water` (over non-shadow water `target ∈ {0,1,2}`) and legacy `water_shadow_proxy` (`(m[CLEAR,CLEAR]+m[CLEAR,THICK]+m[CLEAR,THIN]) / ...`) explicitly labeled as a non-retention diagnostic. Also stores `global_confusion_4x4` and `per_roi` 4×4 matrices.
2. **Paired ROI-Cluster Bootstrap (`bootstrap.py`):**
   - Resamples unique `roi_id` clusters with replacement ($B = 500$ in CLI/OOF sweeps, default $1{,}000$), sums per-ROI confusion matrices, and recomputes pooled IoU across resamples (never treating adjacent correlated pixels as i.i.d.).
   - Outputs percentile `95% CI` and two-sided bootstrap `p_value = min(1.0, 2.0 * min(mean(diff <= 0), mean(diff >= 0)))`.

### 2.5 Shared Inference Service, FastAPI & Streamlit (`inference.py`, `api/app.py`, `dashboard/app.py`)
- **`inference.py`:** `load_model_from_checkpoint` validates dict schema (`model_state_dict`, `config`), `MODEL_VARIANTS` membership, and strict state-dict loading; enforces `MAX_RASTER_DIM = 4096`; exports GeoTIFFs (`pred_mask` uint8 with `nodata=255`, `shadow_prob` float32 with `nodata=-1.0`, `compress="deflate"`) and `meta-{run_id}.json` containing `checkpoint_sha256`, `config_sha256`, `original_shape`, `crs`, `transform`, `input_product`, `context_coverage`, `zero_support_fraction`, `geometry_status`, `partial_context`, and optional `eval_metrics`.
- **`api/app.py`:** Endpoints `GET /health`, `GET /patches`, `GET /patches/{patch_id}`, `POST /predict`, `GET /runs/{run_id}`, `GET /artifacts/{artifact_id}`; returns `404` for unknown IDs or path traversal outside `artifacts_dir` (`resolve_registered_artifact` enforces `.is_relative_to(...)`), `503` for missing manifest/checkpoint.
- **`dashboard/app.py`:** Displays RGB preview (`B04/B03/B02`), predicted mask (shared legend), geometry candidate prior, per-pixel spatial support (`Mean`, `Zero` %), uncalibrated shadow score, reference mask, shadow error map, metrics (`Shadow IoU`, `Precision/Recall`, `Clear-Water Retention`, `Context Support`, `Valid Pixels`), explicit fallback/partial-context banners, and GeoTIFF/JSON export buttons.

---

## 3. Experimental Setup, Hyperparameters & Atomic Recovery

### 3.1 Canonical Training Configurations (`configs/*.yaml`)
| Parameter | `baseline.yaml` (`B1`) | `hard_geometry.yaml` (`B3`) | `hybrid/zero_prior/support_only/wrong_azimuth/shuffled_cloud` (`B4–B6`) | `baseline_2000_weighted.yaml` | `ssl.yaml` (`B2`, Deferred) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Backbone / Base Ch** | `unet` / `32` | `unet` / `32` | `unet` / `32` | `unet` / `32` | `unet` / `32` |
| **Freeze Backbone** | `false` | `true` (eval-only, `epoch=0`) | `true` (`model.backbone.eval()`) | `false` | `false` |
| **Heights (`m`)** | N/A | `500..8000` (step `500`, `max`) | `500..8000` (step `500`, `max`) | N/A | N/A |
| **Crop / Crops per Patch** | `256` / `1` | `256` / `1` | `256` / `1` | `256` / `8` | `256` / `1` |
| **Batch / LR / WD** | `4` / `5e-4` / `1e-4` (AdamW) | Eval-only (`0` trainable params) | `4` / `5e-4` / `1e-4` (AdamW) | `4` / `5e-4` / `1e-4` (AdamW) | `4` / `3e-4` / `1e-4` |
| **Epochs / Patience** | `20` / `5` (or `12` in `w05` sweeps) | `0` (deterministic) | `15` / `5` (`12` in `w05` sweeps) | `20` / `6` | `20` / `5` |
| **Loss Variants** | Unweighted CE (`configs/baseline.yaml`) or `w05` (`use_class_weights=true, dice_weight=0.5`) | Unweighted CE (`val_summary`) or `w05` (`locked_test_509_w05`) | Unweighted CE (`val_summary`) or `w05` (`runs_w05`) | Weighted CE + `dice_weight=0.5` | Unweighted CE |

### 3.2 Atomic Writes & Hash-Verified Recovery (`scripts/train.py`, `scripts/run_phase_d.py`)
- Checkpoints (`best.pt`), `history.json`, and `summary.json` are written atomically via `.tmp` + `os.replace`.
- `summary.json` persists `manifest_digest`, `config_hash`, `checkpoint_sha256`, and `baseline_checkpoint_sha256`, plus separate `seed` (optimization/augmentation) and `sampling_seed` (`nested_train_groups` ROI sampling) controls (`scripts/train.py`, `scripts/run_phase_d.py`) and pinned runtime lockfile `requirements.lock` (`80` packages).
- `run_phase_d.py` (`_run_or_load`) skips a completed run **only** when all four hashes match current manifest/config/files on disk.

---

## 4. Datasets, Label Budgets & Exact Measured Pixel Counts (`artifacts/cloudsen12_eval/budget_counts.json`)

Both real datasets stream Sentinel-2 L2A GeoTIFFs (`high` label quality, `real_proj_shape` crop applied, `valid_angle_rate = 1.0`, `0` missing solar angles, `0` nodata pixels, `0` ROI/acquisition/`sha256`/CRS-bbox overlaps across splits):

### 4.1 CloudSEN12+ `509×509` Subset (`manifests/cloudsen12_l2a_manifest.parquet`, 50 ROIs / 250 Patches)
- **Manifest Digest:** `2a746a723cf1d6fc6bca57c80d12e6364b0d12c790a6901e8d71e6956b0dbe20`
- **Overall Class Counts (`CLEAR=0`, `THICK=1`, `THIN=2`, `SHADOW=3`, `IGNORE=255`):** `33,987,516` Clear | `17,228,610` Thick | `7,210,322` Thin | `6,343,802` Shadow | `0` Ignore.

| Partition / Nested Budget (`seed=42`) | ROIs | Patches | Valid Labeled Pixels | Shadow Pixels | Water Pixels (`lc10=80`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`train` (100%)** | `30` | `150` | `38,862,150` | `3,908,298` | `3,091,435` |
| — Nested `10%` | `3` | `15` | `3,886,215` | `180,743` | `254,030` |
| — Nested `25%` | `8` | `40` | `10,363,240` | `770,025` | `316,815` |
| — Nested `50%` | `15` | `75` | `19,431,075` | `1,975,259` | `2,812,855` |
| **`val`** | `10` | `50` | `12,954,050` | `1,112,025` | `1,062,350` |
| **`test` (Locked Holdout)** | `10` | `50` | `12,954,050` | `1,323,479` | `411,025` |

### 4.2 CloudSEN12+ `2,000×2,000` Collection (`manifests/cloudsen12_l2a_2000_manifest.parquet`, 26 ROIs / 26 Scenes)
- **Manifest Digest:** `17e505240c53d7524d633ff19bed8e93fd6e02fbb02d3ed7487aa74e67fedd07`
- **Overall Class Counts:** `54,616,466` Clear | `26,946,990` Thick | `8,571,530` Thin | `13,865,014` Shadow | `0` Ignore.

| Partition | ROIs / Scenes | Valid Pixels | Shadow Pixels | Water Pixels (`lc10=80`) |
| :--- | :---: | :---: | :---: | :---: |
| **`train`** | `12` | `48,000,000` | `3,666,471` | `7,705,421` |
| **`val`** | `8` | `32,000,000` | `3,047,636` | `996,534` |
| **`test` (Locked Holdout)** | `6` | `24,000,000` | `7,150,907` | `909,035` |

---

## 5. Complete Measured Experimental Results (`E01–E09`, `B0` & Context Study)

### 5.1 External `B0` Baselines (`eval_external_baselines.py`)
Sen2Cor L2A SCL mapping (`scripts/eval_external_baselines.py`): `{3→SHADOW, 8|9→THICK_CLOUD, 10→THIN_CLOUD, 2|4|5|6|7|11→CLEAR, 0|1→IGNORE (255)}` (`SCL=0` NO_DATA and `SCL=1` SATURATED/DEFECTIVE are excluded from valid pixels rather than folded into `CLEAR`). `external_unetmobv2_v2` shares CloudSEN12+ training geography and serves as reference only (not ranked as an independent baseline).

| Model | Collection & Split | Shadow IoU [95% ROI Boot CI] | Shadow Prec / Rec | mIoU / Acc | Clear-Water Retention (Lost Sh. / Lost Cl.) | Invalid Pred Px |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B0_sen2cor_scl`** | `509×509` `val` (`10` ROIs) | `0.1659` `[0.0832, 0.2396]` | `0.9309 / 0.1679` | `0.4706 / 0.7530` | `91.70%` (`0.055%` / `8.25%`) | `0` |
| **`B0_sen2cor_scl`** | `509×509` `test` (`10` ROIs) | `0.1827` `[0.0932, 0.2770]` | `0.7678 / 0.1934` | `0.3564 / 0.6685` | `98.41%` (`0.145%` / `1.44%`) | `0` (`0` interior `SCL∈{0,1}`) |
| **`B0_sen2cor_scl`** | `2,000×2,000` `val` (`8` ROIs) | `0.1079` `[0.0006, 0.3150]` | `0.5528 / 0.1182` | `0.2408 / 0.5613` | `92.58%` (`0.613%` / `6.81%`) | `2,574,094` (`SCL∈{0,1}`) |
| **`B0_sen2cor_scl`** | `2,000×2,000` `test` (`6` ROIs) | `0.0056` `[0.0, 0.0249]` | `0.4595 / 0.0057` | `0.2176 / 0.4356` | `96.71%` (`1.216%` / `2.07%`) | `0` (`4/6` scenes `0` `SCL=3` px) |
| *`external_unetmobv2_v2`* | `509×509` `val` / `test` | `0.6732` / `0.6390` | `0.8307/0.7803` \| `0.8185/0.7445` | `0.7328/0.8916` \| `0.7268/0.8984` | `99.08%` / `94.72%` | `0` / `0` |
| *`external_unetmobv2_v2`* | `2,000×2,000` `val` / `test` | `0.6599` / `0.7171` | `0.8890/0.7191` \| `0.9187/0.7656` | `0.6524/0.9083` \| `0.7107/0.8539` | `98.37%` / `98.31%` | `0` / `0` |

### 5.2 Unweighted `509×509` `val` Ablation (`configs/*.yaml`, `seed=42`, `val_summary.json`)
- `B1_unet` (`100%`): `shadow_iou = 0.2699`, `precision = 0.3813`, `recall = 0.4804`, `clear_water_retention = 40.86%`.
- `B1_unet` (`25%`): `shadow_iou = 0.2681`, `precision = 0.3892`, `recall = 0.4628`, `clear_water_retention = 39.60%`.
- `B3_hard_geometry` (`25%`): `shadow_iou = 0.2681`, `recall = 0.4628`, `clear_water_retention = 39.60%` (lifted from `0.2291` prior to adding `support > 0` gating).
- `B4_soft_residual` (`0.2677`), `B5_support_only` (`0.2677`), `B6_shuffled_cloud` (`0.2677`), `B6_wrong_azimuth` (`0.2676`), `B5_zero_prior` (`0.2672`): all closely matched `B1` (`clear_water_retention = 39.63–39.66%`).

### 5.3 `E01 / E03 / E04 / E05 / E07` + P1 Diagnostics: Weighted CE + Dice `0.5` (`w05`) on `509×509`

#### A. 25%-Label 3-Seed Means (`seeds 42, 43, 44`, `10` ROIs each, `val_w05_25pct_3seeds.json` & `locked_test_509_w05.json`, True 4×4 Water Confusion)

| Variant | Val Mean IoU (s42 / s43 / s44) | Val Prec / Rec | Val Clear-Water Retention (Lost Sh.) | Test Mean IoU (s42 / s43 / s44) | Test Prec / Rec | Test Clear-Water Retention (Lost Sh.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1_unet`** | `0.2891` (`0.3079 / 0.2681 / 0.2913`) | `0.3660 / 0.5783` | `0.47%` (`96.00%`) | `0.2285` (`0.2545 / 0.2315 / 0.1995`) | `0.2576 / 0.6750` | `7.69%` (`84.01%`) |
| **`B3_hard_geometry`** | **`0.3400`** (`0.3627 / 0.3114 / 0.3459`) | **`0.4628`** / `0.5614` | **`54.10%` (`41.60%`, `+53.6` pts)** | **`0.2353`** (`0.2681 / 0.2356 / 0.2022`) | **`0.2705`** / `0.6505` | **`34.12%` (`55.89%`, `+26.4` pts)** |
| **`B4_soft_residual`** | `0.2902` (`0.3079 / 0.2714 / 0.2913`) | `0.3707 / 0.5717` | `0.49%` (`95.84%`) | `0.2282` (`0.2547 / 0.2303 / 0.1996`) | `0.2586 / 0.6669` | `7.72%` (`83.93%`) |
| **`B5_support_only`** | `0.2897` (`0.3079 / 0.2698 / 0.2913`) | `0.3695 / 0.5723` | `0.48%` (`95.88%`) | `0.2282` (`0.2548 / 0.2302 / 0.1996`) | `0.2584 / 0.6680` | `7.72%` (`83.93%`) |
| **`B5_zero_prior`** | `0.2899` (`0.3079 / 0.2704 / 0.2913`) | `0.3700 / 0.5719` | `0.48%` (`95.59%`) | `0.2281` (`0.2548 / 0.2297 / 0.1996`) | `0.2582 / 0.6681` | `7.71%` (`83.93%`) |
| **`B6_wrong_azimuth`** | `0.2901` (`0.3079 / 0.2710 / 0.2913`) | `0.3702 / 0.5724` | `0.48%` (`95.60%`) | `0.2281` (`0.2548 / 0.2298 / 0.1996`) | `0.2582 / 0.6683` | `7.72%` (`83.94%`) |

*Note on legacy `water_shadow_proxy`:* Before P0 audit correction, clear-water metrics (`30.37% → 64.41%` val; `21.29% → 47.19%` test) were inflated because water pixels obscured by cloud or reference shadow remained in the retention numerator (`water_shadow_proxy`). True 4×4 `clear_water_retention` reveals `B1` retains only `0.47%` (`val`) and `7.69%` (`test`) of clear water pixels due to `84.0–96.0%` false-shadow misclassifications, which `B3` cuts by `+53.6` pts (`val`) and `+26.4` pts (`test`).

#### B2. Seed-Separated `25%`-Label Evaluation (`sampling_seed = 42` Fixed Across `model_seed ∈ {42, 43, 44}`, `val_w05_fixedsub_25pct_3seeds.json`, `locked_test_509_w05_fixedsub.json`)
To decouple optimization variance from ROI-subset selection variance (`Audit p.2 & p.5`), `sampling_seed = 42` was held fixed while varying model initialization/shuffle seed (`42, 43, 44`):
- **`B1_unet` (`25%` fixed ROIs):** `val` IoU `0.3079 / 0.3199 / 0.3161` (`mean = 0.3146`, `SD = 0.0061`, `CWR = 0.44%`); `test` IoU `0.2545 / 0.2648 / 0.2588` (`mean = 0.2594`, **`SD = 0.0052`** vs `0.0276` when sampling seed varied, `CWR = 15.30%`).
- **`B3_hard_geometry` (`25%` fixed ROIs):** `val` IoU `0.3627 / 0.3778 / 0.3161` (`mean = 0.3522`, `CWR = 58.19% / 58.78% / 0.11%`, `mean = 39.03%`); `test` IoU `0.2681 / 0.2909 / 0.2588` (`mean = 0.2726`, `CWR = 58.09% / 62.48% / 0.00%`, `mean = 40.19%`). On `seed = 43`, `B3` achieves `+0.0364` `test` IoU over `B1` (`95% CI [0.00015, 0.05629]`, `p = 0.048`) alongside `+39.30` pts clear-water retention; on `seed = 44`, `B3` matches `B1` identically (`0.0%` CWR), showing `B3` water filtering remains gated by Stage-1 cloud-mask quality.
- **`B4_soft_residual` / `B5_support_only` / `B5_zero_prior` / `B6_wrong_azimuth`:** All remained tightly clustered at `0.3144–0.3145` (`val`, `CWR = 0.44%`) and `0.2596` (`test`, `SD = 0.0051–0.0052`, `CWR = 15.31%`).

#### C. Locked Test Label-Budget Curve (`seed=42`, `509×509`, `locked_test_509_w05.csv`)

| Budget | `B1_unet` IoU (CWR) | `B3_hard_geometry` IoU (CWR) | `B4_soft_residual` IoU (CWR) | `B5_support_only` IoU | `B5_zero_prior` IoU | `B6_wrong_azimuth` IoU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10%`** | `0.2647` (`21.98%`) | `0.2647` (`21.98%`) | `0.2650` (`21.99%`) | `0.2648` | `0.2649` | `0.2648` |
| **`25%`** | `0.2545` (`22.73%`) | **`0.2681` (`58.09%`)** | `0.2547` (`22.74%`) | `0.2548` | `0.2548` | `0.2548` |
| **`50%`** | `0.2374` (`24.02%`) | **`0.2394` (`42.40%`)** | `0.2352` (`23.76%`) | `0.2354` | `0.2285` | `0.2301` |
| **`100%`** | `0.2578` (`17.84%`) | `0.2593` (`31.09%`) | `0.2603` (`17.59%`) | `0.2583` | `0.2554` | `0.2587` |

#### D. P1 Geometry Isolation, Fallback Proof & `B4` Collapse Diagnostics (`scripts/run_audit_p1.py` -> `artifacts/cloudsen12_eval/p1_diagnostics.json`, `fig4_p1_isolation_and_diagnostics.png`, `fig5_sen2cor_scl_audit.png`)
1. **Exact fallback & deliberately cropped source clouds:** Across `seeds 42, 43, 44`, removing solar angles (`available=0`) or setting `support=0` yields `max_abs_diff = 0.0` vs `B1_unet` for both `B3` and `B4`; on test `support == 0` pixels (`207,626` ref shadow px), `B1`, `B3`, and `B4` have identical shadow recall (`0.6815`, `0.6214`, `0.7069`). Crucially, deliberately cropping exterior source clouds from `509×509 → 256×256 → 128×128` across `10` shadowed test patches while scoring the identical central `128×128` target core (`27,805` ref shadow px) reduces `mean_support` from `20.51% → 8.48% → 2.44%` (`mean_zero_support_fraction = 67.28%`, `max_abs_diff_zero_support = 0.0`). On the `128×128` crop, `B4` retains near-identical recall (`0.6677`, `IoU = 0.5630`) vs `B1` (`0.6679`, `IoU = 0.5632`), whereas `B3` drops `-3.07` pts recall (`0.6372`, `IoU = 0.5379`) because nonzero residual support (`32.72%`) still penalizes true shadows whose higher cloud lies outside the crop.
2. **Recall-matched threshold vs. true & corrupted geometry (`25%` `w05`):** Raising `B1` shadow logit threshold on `val` to match `B3`'s exact `val` recall (`matched_bias = -0.301 / -0.031 / -0.130`) keeps `B1_recall_matched` clear-water retention at only **`0.34–0.63%`** (`val`) and **`23.05% / 0.24% / 0.13%`** (`test`), whereas **`B3_hard_geometry`** beats **both** recall-matched `B1`, `B3_wrong_azimuth` (`+180°`), and `B3_shuffled_cloud` on `clear_water_retention` and `shadow_iou` on `val` (`0.3627/0.3114/0.3459` vs `0.3349/0.2852/0.3154`) and `test` (`seed 42`: `58.09%` vs `50.77%` wrong-az / `35.82%` shuf / `23.05%` `B1_matched`; `seed 43`: `20.84%` vs `16.85%` / `3.06%` / `0.24%`; `seed 44`: `23.43%` vs `22.28%` / `4.59%` / `0.13%`). Support-bin decomposition also confirms recall loss in `B3` concentrates specifically in low positive support `0 < sup <= 0.25` (`0.6365 → 0.5792` `seed 42` test).
3. **`B4_soft_residual` inactivity & prior resolution diagnosis (`test`):** `ShadowFusion` receives active input on `84.52%` of pixels (`mean_prior_on_active = 0.51–0.59`), yet learns near-zero residual weights (`mean_abs_delta_logit_on_active = 0.0122 / 0.1812 / 0.0070`; pixel flips vs `B1` `0.039% / 1.14% / 0.023%`; zeroing `prior` changes IoU by `0.2547→0.2547`, `0.2303→0.2291`, `0.1996→0.1996`). Meanwhile, binary `prior > 0.1` alone overlaps ground-truth shadows at only `0.083–0.099` IoU (`77–83%` recall) due to coarse `500 m` height discretization (`86.6 px` step at `60°` SZA) across 16 uniform heights.

### 5.4 `E08` & `2,000×2,000` 3-Fold OOF Context Study (`context_study_2000_oof.json`, `locked_test_2000_context_oof.json`)

**A. Synthetic Cloud-Source Support & Memory Benchmark (`Review p.7`):**
- Central `256×256` target support (`16` heights `0.5–8 km`):
  - `SZA = 30°`: `24.63%` (`256 px`) → `51.86%` (`509 px`) → `100.00%` (`2,000 px`, `+48.14` pts).
  - `SZA = 45°`: `12.94%` (`256 px`) → `28.61%` (`509 px`) → `100.00%` (`2,000 px`, `+71.39` pts).
  - `SZA = 60°`: `6.15%` (`256 px`) → `15.21%` (`509 px`) → `68.99%` (`2,000 px`, `+53.78` pts).
- `2,000×2,000` projection peak traced Python RAM: **streaming `91.55 MiB`** (`89.96–140.15 ms`) vs **stacked `503.54 MiB`** (`157.73–293.78 ms`), **`max_abs_diff = 0.0`**.

**B. Dedicated `2,000×2,000` Full-Scene `B1_unet` Validation (`baseline_2k_weighted_b1_f100_s42`):**
- Best epoch `7`, `val_shadow_iou = 0.3042`, `shadow_dice = 0.4664`, `shadow_precision = 0.4643`, `shadow_recall = 0.4686`, `accuracy = 0.7303` across `32,000,000` validation pixels.

**C. Fixed Central `256×256` Target OOF Comparison (`60` OOF Train Targets across `3` recorded `oof_folds_rois`, `selection_split="val"`, `n=8` Val / `n=6` Test Scenes):**

- **Central Target Clear-Water Availability Check (`eval_scene_central_counts`):** On `val`, 2 of 8 windows (`ROI_13163`, `ROI_14206`) contain `19,750` `reference_clear_water` pixels. On `test`, **all 6 central `256×256` windows contain `0` reference clear-water pixels** (`ROI_13862`: `5,826` water = shadow/cloud; `ROI_15778`: `3,661` water = shadow/cloud; remaining 4 = `0`), so `clear_water_retention` is strictly `None` (`N/A`) on all `test` 2k context arms.

| Arm | Source Context | Val IoU (`8` scenes) | Val Clear-Water Ret. | Test IoU (`6` scenes, `val`-selected) | Test Clear-Water Ret. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B1_unet`** | `256 px` | `0.6788` | `64.65%` | `0.3341` | `N/A (0 ref clear water)` |
| **`B5_zero_prior`** | `256/509/2,000` | `0.7472` | `71.35%` | `0.0252` | `N/A` |
| **`B3_hard_geometry`** | `256/509/2,000` | `0.6788` | `64.65%` | `0.3341` | `N/A` |
| **`B4_soft_residual`** | `256 px` | `0.7276` | `65.26%` | `0.3919` | `N/A` |
| **`B5_support_only`** | `256 px` | `0.7278` | `65.58%` | `0.3552` | `N/A` |
| **`B6_wrong_az` / `B6_shuf` / `B6_blk_shuf`** | `256 px` | `0.7216 / 0.7268 / 0.7258` | `65.44 / 65.13 / 65.08%` | `0.3649 / 0.3844 / 0.3873` | `N/A` |
| **`B4_soft_residual`** | **`509 px`** | `0.7873` | **`71.92%`** | **`0.4434`** | `N/A` |
| **`B5_support_only`** | `509 px` | **`0.7945`** | `71.76%` | `0.3757` | `N/A` |
| **`B6_wrong_az` / `B6_shuf` / `B6_blk_shuf`** | `509 px` | `0.7573 / 0.7861 / 0.7847` | `71.59 / 71.49 / 71.50%` | `0.3637 / 0.3871 / 0.3784` | `N/A` |
| **`B4_soft_residual`** | **`2,000 px`** | `0.7831` | `71.70%` | `0.0114` | `N/A` |
| **`B5_support_only`** | `2,000 px` | `0.7804` | `72.06%` | `0.0816` | `N/A` |
| **`B6_wrong_az` / `B6_shuf` / `B6_blk_shuf`** | `2,000 px` | **`0.7890`** / `0.7803 / 0.7798` | `71.31 / 71.15 / 71.19%` | `0.0290` / **`0.3626`** / `0.2984` | `N/A` |

- **Paired ROI-cluster bootstrap (`B=500`, `B4` minus comparator):**
  - **Val (`n=8`):** vs `B5_support_only`: `-0.0001` (`p=0.884`) at `256 px`, `-0.0072` (`p=1.0`) at `509 px`, `+0.0028` (`p=0.736`) at `2,000 px`; vs `B6_block_shuffled`: `0.7831 vs 0.7798` at `2,000 px`.
  - **Locked Test (`n=6`, leak-free `selection_split="val"`):** vs `B5_support_only`: `+0.0367` (`p=0.196`) at `256 px`, `+0.0677` (`p=0.684`, `95% CI [-0.000012, 0.2834]`) at `509 px`, `-0.0702` (`p=0.640`) at `2,000 px`; vs `B6_block_shuffled`: `+0.0046` (`p=0.196`) at `256 px`, `+0.0650` (`p=0.196`) at `509 px`, `-0.2870` (`p=0.196`) at `2,000 px`.
- **Leave-One-Scene-Out (`LOO`, `locked_test_2000_context_oof.json`):** On `509 px`, dropping `ROI_15476` reduces `B4` IoU from `0.4434` to `0.1239`, while dropping `ROI_13862` zeroes `b4_minus_support_only` (`0.4597 vs 0.4597`, diff `-3.2e-6`), showing high single-scene sensitivity at `n=6`. On `2,000 px`, `val`-selected `B4` collapses to `0.0114` while `B6_shuffled_cloud` scores `0.3626`.

### 5.5 `E06` Height-Grid Discretization & `E09` CPU Efficiency
- **`E06` (`e06_height_sensitivity.json` on `509×509` `w05` `val`, plus `15`-ROI out-of-sample `e06_100m_confirm_15rois.json`, `fig6_fresh_holdout_and_step_size.png`):**
  - On `val`, `B4_soft_residual` stays invariant at `0.30790–0.30792` (`cwr = 0.47%`) across all height grids, whereas **`B3_hard_geometry` improves monotonically** (`0.3534` `4 pts` → `0.3627` `500 m` → `0.3665` `250 m` → **`0.3688`** `100 m`, `58.65%` recall, `57.41%` CWR); `mean` (`0.2663`) and `weighted` (`0.2747`) severely drop recall.
  - **Out-of-sample `15`-ROI check (`75` brand-new patches, `19.43M` px, `608,979` clear water px, `e06_100m_confirm_15rois.json` & `e06_confirm_15rois_baseline.json`):** Freezing the `100 m` step and testing on `15` new ROIs raises `B3` recall (`0.4474 → 0.4553`), **but** slightly trims CWR (`71.42% → 65.71%`) and leaves IoU at `0.2166` vs `0.2177` (`500 m`), showing denser steps trade water precision for slight recall gain while `500 m` still lifts CWR by `+40.3–71.3` pts over `B1_matched` across all 3 seeds (`0.2177` vs `0.1919` s42; `0.1878` vs `0.1689` s43; `0.1991` vs `0.1844` s44).

### 5.6 Fresh `25`-ROI Confirmatory Regional Holdout (`eval_fresh_holdout.py`, `fresh_holdout_25rois_eval.json`, `fig6_fresh_holdout_and_step_size.png`)
Tested on **`25` completely unseen CloudSEN12+ `test` ROIs (`125` patches, `32,385,125` valid pixels, `4,329,020` water px, `2,197,111` reference clear-water px)** strictly disjoint in `roi_id`, `acquisition_id`, `sha256`, and WGS84 footprints from all `50` pilot ROIs and `26` large scenes, applying **frozen `val`-tuned recall-matching thresholds (`-0.3011 / -0.0312 / -0.1303`) without re-tuning**:

| Model / Arm (3-Seed Mean, `seeds 42,43,44`) | Shadow IoU | Shadow Prec / Rec | True Clear-Water Retention | Clear Water Lost to Shadow |
| :--- | :---: | :---: | :---: | :---: |
| **`B0_sen2cor_scl`** *(operational baseline)* | `0.1701` `[0.105, 0.238]` | `0.8560 / 0.1751` | `87.70%` | — (`0` invalid pred) |
| **`B1_unet` (`25%` `w05`)** | `0.2328` | `0.2649 / 0.6589` | `1.52%` | `87.2–99.4%` |
| **`B1_recall_matched`** *(frozen `val` bias)* | `0.2349` | `0.2702 / 0.6440` | `3.02%` | `87.2–99.3%` |
| **`B3_hard_geometry`** | **`0.2656`** (`+0.033`) | **`0.3183`** / `0.6186` | **`48.68%` (`+47.2` pts vs B1, `+45.7` vs B1_m)** | `37.7–49.7%` |
| **`B3_wrong_azimuth` (`+180°`)** | `0.2547` | `0.3090 / 0.5939` | `47.62%` | `40.5–49.6%` |
| **`B3_shuffled_cloud`** | `0.2547` | `0.3039 / 0.6133` | `41.46%` | `46.2–57.2%` |
| **`B4_soft_residual`** | `0.2348` | `0.2689 / 0.6522` | `1.55%` | `87.2–99.4%` |

- `B3` beats `B3_shuffled_cloud` on IoU across all 3 seeds (`p = 0.060` / `0.072` / `0.032`) and lifts clear-water retention by `+45.7` pts over `B1_recall_matched` (`3.02% → 48.68%`), while `B4_soft_residual` (`0.2348`, `1.55%` CWR) confirms no improvement over `B1` (`0.2328`, `1.52%`) out-of-sample.
- **`E09` (`cpu_profile.json`, `10` `509×509` patches on CPU):**
  - `B1_unet` (`1,927,972` params): `323.1 ms/patch` mean (`p50 = 330.3 ms`, `p95 = 350.2 ms`), `0.005 MB` Python traced alloc.
  - `B4_soft_residual` (`1,929,157` params): `349.0 ms/patch` mean (`+8.0%`, `p50 = 342.2 ms`, `p95 = 405.9 ms`), `11.87 MB` peak Python traced alloc.

---

## 6. Evaluation & Audit Guide (Engineering, Security & Threats to Validity)

### 6.1 Automated Test Suite Verification (`tests/`, `30 passed, 0 failed`)
Run `.\.venv\Scripts\pytest.exe -v` (and `.\.venv\Scripts\python.exe docs/shadowsense_water_audit.py`) to verify:
- **`tests/test_cloudsen12_ingest.py` (`3` tests):** L2A/L1C band indices, padding strip (`512→509`), nodata mapping, `lc10` water mask extraction, ROI & acquisition split isolation.
- **`tests/test_data_registry.py` (`5` tests):** Unknown label rejection/mapping, GeoTIFF CRS/transform/nodata roundtrip, SQLite FK/check constraints, deterministic ROI nesting.
- **`tests/test_geometry.py` (`9` tests):** Cardinal displacements, zero-zenith identity, large off-patch shifts, non-wrapping edges, rotated affine transform, `357` shift brute-force verification, streaming vs stacked exactness (`max_abs_diff = 0`), negative/empty height/azimuth/spacing errors.
- **`tests/test_models_metrics.py` (`7` tests):** Zero-init baseline identity, missing-angle fallback, `IGNORE=255` loss/metric masking, §7.3 SSL checkpoint gate, paired ROI bootstrap, `support == 0` mixed-batch NaN safety, `B5_support_only` & `B6_shuffled_cloud`, plus all 5 exact 4×4 `test_water_metrics_audit_cases` cases.
- **`tests/test_phase_d_setup.py` (`5` tests):** YAML configs valid, `B3` eval-only path, Sen2Cor SCL mapping (`0,1→IGNORE`), hash-verified atomic resume + cross-UTM WGS84 bbox intersection audit, and clean-directory rebuild + disjoint OOF fold + `sampling_seed` provenance verification.
- **`tests/test_e2e_api.py` (`1` comprehensive test):** Smoke generation, `B1`/`B4` training, `/predict` valid + fallback contracts, `/runs`, `/artifacts`, `404`/`503` policies, shared CLI/API parity, path traversal block, untrusted checkpoint rejection.

### 6.2 Limitations & Threats to Validity (Required Disclosures in Any Paper)
1. **Unproven directional `B4` benefit on current sample sizes:** With `30` train / `10` val / `10` test ROIs at `509×509` and `12` train / `8` val / `6` test scenes at `2,000×2,000` (with leak-free `selection_split="val"`), `B4_soft_residual` does **not** achieve statistically significant shadow IoU improvement over matched controls (`B5_support_only`, `B6_shuffled_cloud`, `B6_block_shuffled`), falsifying any strong directional-fusion claim under the frozen `+3.0` IoU acceptance rule while demonstrating consistent water-retention gains from `B3_hard_geometry` (`+53.6` pts val, `+26.4` pts test under true 4×4 clear-water retention; corroborated against recall-matched `B1`, `+180°`, and shuffled controls in `P1`).
2. **`E02` SSL Deferral:** Because no verified 6-band L2A MoCo/DeepCluster encoder was available, `B2_ssl_unet` comparisons remain deferred rather than substituting mismatched RGB/ImageNet weights.
3. **Physical Modeling Simplifications:** Assumes flat terrain, near-nadir sensor viewing angle (omitting terrain relief displacement and viewing parallax), uniform maximum/Gaussian height aggregation over `[0.5, 8.0] km`, and uncalibrated output scores.
4. **Geographic Audit Caveat on `external_unetmobv2_v2`:** Published CloudSEN12+ benchmark weights overlap geographically with CloudSEN12+ ROIs and are presented strictly as a non-independent upper reference, never ranked alongside unseen-ROI baselines.
5. **Dual-Side Demo Trade-Off (`demo_b1_vs_b3_509.png`):** On test patch `ROI_05145__20200630T201851_20200630T202618_T08VNM`, `B3` recovers `16,886` clear water pixels (`0.0% → 34.0%` clear-water retention) while losing `16,342` true shadow pixels due to `500 m`-step prior mismatch or off-patch shadow geometry—illustrating the precision/recall trade-off honestly.

### 6.3 Exact End-to-End Reproduction Commands (Clean Rebuild -> Acquisition -> Full Artifacts)

```powershell
# 1. Clean environment setup from pinned lockfile & full verification suite (30 pytest tests + 6 water audit tests)
uv pip install -r requirements.lock
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe docs/shadowsense_water_audit.py

# 2. Data acquisition & strict P0 manifest audits (509x509 50-ROI subset & 2,000x2,000 26-scene collection)
.\.venv\Scripts\python.exe scripts/ingest_cloudsen12.py --product l2a --max-train-rois 30 --max-val-rois 10 --max-test-rois 10 --workers 8 --seed 42
.\.venv\Scripts\python.exe scripts/ingest_cloudsen12.py --product l2a --real-proj-shape 2000 --manifest manifests/cloudsen12_l2a_2000_manifest.parquet --db artifacts/cloudsen12_2000_registry.db --max-train-rois 12 --max-val-rois 8 --max-test-rois 6 --workers 8 --seed 42
.\.venv\Scripts\python.exe scripts/audit.py --manifest manifests/cloudsen12_l2a_manifest.parquet --db artifacts/cloudsen12_registry.db --require-acquisition-id
.\.venv\Scripts\python.exe scripts/audit.py --manifest manifests/cloudsen12_l2a_2000_manifest.parquet --db artifacts/cloudsen12_2000_registry.db --require-acquisition-id

# 3. Reproduce all 509x509 label budgets (10%, 25%, 50%, 100%) + seed-separated 25% sweep (fixed sampling_seed=42)
.\.venv\Scripts\python.exe scripts/run_phase_d.py --manifest manifests/cloudsen12_l2a_manifest.parquet --output-dir artifacts/cloudsen12_runs_w05 --seeds 42 --fractions 0.1 0.25 0.5 1.0 --variants B1 B3 B4 B5 B5_support B6 --epochs 12 --use-class-weights --dice-weight 0.5 --exp-prefix w05
.\.venv\Scripts\python.exe scripts/run_phase_d.py --manifest manifests/cloudsen12_l2a_manifest.parquet --output-dir artifacts/cloudsen12_runs_w05_fixedsub --seeds 43 44 --sampling-seed 42 --fractions 0.25 --variants B1 B3 B4 B5 B5_support B6 --epochs 12 --use-class-weights --dice-weight 0.5 --exp-prefix w05_fixedsub
.\.venv\Scripts\python.exe scripts/evaluate.py --manifest manifests/cloudsen12_l2a_manifest.parquet --split test --checkpoints artifacts/cloudsen12_runs_w05/ --output artifacts/cloudsen12_eval/locked_test_509_w05.json --n-bootstrap 500 --seed 42
.\.venv\Scripts\python.exe scripts/run_audit_p1.py

# 4. External B0 Sen2Cor audit + 2,000x2,000 baseline training & leak-free 3-fold OOF context study
.\.venv\Scripts\python.exe scripts/eval_external_baselines.py --manifest manifests/cloudsen12_l2a_2000_manifest.parquet --split test --save-overlay-dir artifacts/cloudsen12_eval/scl_overlays --output artifacts/cloudsen12_eval/locked_test_2000_b0.json
.\.venv\Scripts\python.exe scripts/train.py --config configs/baseline_2000_weighted.yaml --manifest manifests/cloudsen12_l2a_2000_manifest.parquet --seed 42 --fraction 1.0 --output-dir artifacts/cloudsen12_2k_runs --db artifacts/cloudsen12_2000_registry.db
.\.venv\Scripts\python.exe scripts/context_experiment.py --manifest manifests/cloudsen12_l2a_2000_manifest.parquet --baseline-checkpoint artifacts/cloudsen12_2k_runs/baseline_2k_weighted_b1_f100_s42/best.pt --eval-split test --oof-folds 3 --epochs 20 --dice-weight 0.5 --output artifacts/cloudsen12_eval/locked_test_2000_context_oof.json

# 5. Reproduce all figures (fig1..fig6), budget tables, fresh 25-ROI & 15-ROI holdouts, clean rebuild, and B1 vs B3 walkthrough demo
.\.venv\Scripts\python.exe scripts/eval_fresh_holdout.py --n-rois 25 --output artifacts/cloudsen12_eval/fresh_holdout_25rois_eval.json
.\.venv\Scripts\python.exe scripts/eval_fresh_holdout.py --manifest manifests/cloudsen12_l2a_e06_confirm_manifest.parquet --output-dir data_cache/cloudsen12_l2a_e06_confirm --db artifacts/cloudsen12_e06_confirm_registry.db --extra-exclude manifests/cloudsen12_l2a_fresh_holdout_manifest.parquet --n-rois 15 --seed 202 --skip-b0 --output artifacts/cloudsen12_eval/e06_confirm_15rois_baseline.json
.\.venv\Scripts\python.exe scripts/eval_height_sensitivity.py --checkpoint artifacts/cloudsen12_runs_w05/w05_hybrid_soft_residual_b4_f25_s42/best.pt --b3-checkpoint artifacts/cloudsen12_runs_w05/w05_hard_geometry_b3_f25_s42/best.pt --manifest manifests/cloudsen12_l2a_manifest.parquet --split val
.\.venv\Scripts\python.exe scripts/eval_height_sensitivity.py --checkpoint artifacts/cloudsen12_runs_w05/w05_hybrid_soft_residual_b4_f25_s42/best.pt --b3-checkpoint artifacts/cloudsen12_runs_w05/w05_hard_geometry_b3_f25_s42/best.pt --manifest manifests/cloudsen12_l2a_e06_confirm_manifest.parquet --split test --output artifacts/cloudsen12_eval/e06_100m_confirm_15rois.json
.\.venv\Scripts\python.exe scripts/verify_clean_rebuild.py
.\.venv\Scripts\python.exe scripts/generate_figures.py
.\.venv\Scripts\python.exe scripts/demo.py --manifest manifests/cloudsen12_l2a_manifest.parquet --b1-checkpoint artifacts/cloudsen12_runs_w05/w05_baseline_unet_b1_f25_s42/best.pt --b3-checkpoint artifacts/cloudsen12_runs_w05/w05_hard_geometry_b3_f25_s42/best.pt --b4-checkpoint artifacts/cloudsen12_runs_w05/w05_hybrid_soft_residual_b4_f25_s42/best.pt --patch-id ROI_05145__20200630T201851_20200630T202618_T08VNM --out-image artifacts/figures/demo_b1_vs_b3_509.png
```
