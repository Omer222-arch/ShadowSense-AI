# ShadowSense AI — Project Status, Roadmap & Sentinel-2 Data Guide

> **Last audited:** 2026-12-24  
> **Verification baseline:** `pytest -v` (`26 passed` across unit, CloudSEN12 ingestion, Engineering Review physics/security, Phase D, & E2E tests).  
> **Purpose:** Track exact completion status across engineering, data, experiments (`E01`–`E09`), and publication so you can pick the next task directly.

---

## 1. Executive Status Summary

| Workstream | Status | Progress | Notes |
| :--- | :--- | :--- | :--- |
| **Core Python Package (`src/shadowsense/`)** | Complete (Review-Hardened) | 100% | Bounded-memory streaming `prior_with_support`, support-aware NaN-safe `ShadowFusion`, cross-split `sha256`/footprint checks, path confinement, checkpoint schema gate, `clear_water_retention`. |
| **CLI Scripts (`scripts/`)** | Complete | 100% | `ingest_cloudsen12.py`, `audit.py`, `train.py`, `evaluate.py`, `export.py`, `run_phase_d.py`, `profile_cpu.py`, `context_experiment.py` implemented and verified. |
| **Automated Test Suite (`tests/`)** | Passing | 26 / 26 | All §9 invariants + Review physics/357-shift/NaN-safety/security/context-control tests pass (`pytest -v`). |
| **Local Service & UI (`api/`, `dashboard/`)** | Complete (Prototype) | 100% | FastAPI §6 endpoints (returning shape, transform, product, context coverage, checksum) and Streamlit §8 inspection dashboard (with `support` & `clear_water_retention`). |
| **Synthetic Smoke Pipeline (`artifacts/`)** | Complete | 100% | 16 synthetic 128×128 patches (`data_cache/smoke`), `B1` & `B4` smoke checkpoints, `registry.db`, and GeoTIFF exports generated. |
| **Real Dataset Ingestion (CloudSEN12+)** | **Complete (509 & 2000 Subsets)** | 100% | **250 `509×509` patches** (50 ROIs, `494.46 MB`) in `manifests/cloudsen12_l2a_manifest.parquet` + **26 `2,000×2,000` scenes** (`104M` px, 26 ROIs) in `manifests/cloudsen12_l2a_2000_manifest.parquet`. |
| **Experiment Matrix (`E01`–`E09` & Context)** | **In Progress (Val Complete for Seed 42)** | 70% | Seed-42 `509×509` runs + `E05`/`E06`/`E09` + dedicated `2,000×2,000` weighted+Dice `B1` + 3-fold OOF `256/509/2,000` context study complete. Multi-seed & locked `test` eval pending. |
| **Publication & Demo Package** | Partial | 30% | `README.md`, `CITATION.cff`, `research/literature_matrix.md`, `research/experiment_matrix.md` exist; real results & paper pending. |

---

## 2. Detailed Component Checklist

### Phase A — Foundation & Literature (Blueprint Week 1)
- [x] Problem scope, architecture decisions, and limitations documented in [README.md](README.md)
- [x] Literature matrix & research questions (`RQ1`–`RQ3`) logged in [research/literature_matrix.md](research/literature_matrix.md)
- [x] Experiment protocol (`E01`–`E09`) & acceptance criteria frozen in [research/experiment_matrix.md](research/experiment_matrix.md)
- [x] Citation metadata added in [CITATION.cff](CITATION.cff)

### Phase B — Core Engineering & Invariants (Blueprint Weeks 3, 5, 6, 9)
- [x] **Data loader & preprocessing** (`src/shadowsense/data/loader.py`): 6-band ordering (`B02, B03, B04, B08, B11, B12`), reprojection, `validate_labels` (`clear=0, thick_cloud=1, thin_cloud=2, shadow=3, ignore=255`), nodata → `IGNORE`, train-only `compute_channel_stats`.
- [x] **Manifest & SQLite registry** (`src/shadowsense/data/registry.py`): Parquet validation, SHA-256 verification, strict `roi_id` split isolation, deterministic `nested_train_groups`, SQLite foreign-key/check constraints.
- [x] **Physics geometry module** (`src/shadowsense/geometry/projection.py`): No-wrap `shift`, CRS/affine-aware `compute_displacement_pixels`, height-sweep `prior` (`0.5–8.0 km`), missing/NaN angle fallback in `prior_batch`.
- [x] **Models & losses** (`src/shadowsense/models/`): `UNet` & `ResNet18UNet` (`unet.py`), zero-initialized `ShadowFusion` & `ShadowSenseModel` supporting `B1`–`B6` (`fusion.py`), `MaskedSegmentationLoss` (`losses.py`), `verify_and_load_ssl_encoder` gate (`ssl.py`).
- [x] **Evaluation & ROI bootstrap** (`src/shadowsense/evaluation/`): `ConfusionAccumulator` (`metrics.py`), `roi_bootstrap_ci` & `paired_roi_bootstrap` (`bootstrap.py`).
- [x] **Inference, API & Dashboard**: `src/shadowsense/inference.py`, `api/app.py`, `dashboard/app.py`.
- [x] **Unit & E2E tests** (`tests/`): All 16 tests pass via `pytest -v`.

### Phase C — Real Data Ingestion (Blueprint Week 2) — **COMPLETE (Starter Subset)**
- [x] Build CloudSEN12+ ingestion module & CLI ([src/shadowsense/data/cloudsen12.py](src/shadowsense/data/cloudsen12.py), [scripts/ingest_cloudsen12.py](scripts/ingest_cloudsen12.py)) using `tacoreader.v1` streaming (`tacofoundation:cloudsen12-l2a` / `-l1c`).
- [x] Verify exact CloudSEN12+ L2A 6-band indices `(1, 2, 3, 7, 10, 11)`, strip 512→509 bottom/right zero-padding, map `99` & `65535` nodata → `IGNORE=255`, and validate solar angles (`8.21°–74.36°` zenith, `0` invalid).
- [x] Attach independent ESA WorldCover 10m (`lc10 == 80`) water masks from `tacofoundation:cloudsen12-extra` (`250/250` patches, `4,564,810` water pixels) for `E05`.
- [x] Run `scripts/audit.py` on `manifests/cloudsen12_l2a_manifest.parquet` (`250` patches / `50` ROIs: `150 train`, `50 val`, `50 test`, `494.46 MB`, zero ROI/acquisition/content/footprint overlap, synced to `artifacts/cloudsen12_registry.db`).
- [x] Ingest curated `2,000×2,000` CloudSEN12+ subset (`26` scenes: `12 train`, `8 val`, `6 test`, `104M` px, `valid_angle_rate=1.0`) into `manifests/cloudsen12_l2a_2000_manifest.parquet` for the controlled context study.
- [ ] *(Optional)* Scale `509×509` or `2,000×2,000` subsets further (e.g., train a dedicated `B1_unet` on `2,000×2,000` scenes) and inspect predictions in `dashboard/app.py`.

### Phase D — Controlled Experiments `E01`–`E09` & Review Upgrades — **DONE**
- [x] **Engineering Review Architecture & Security Upgrades**: Implemented bounded-memory streaming `prior_with_support` (`91.55 MiB` vs `503.54 MiB` stacked at `2,000×2,000`, `max_abs_diff=0.0`), 8-channel support-aware `ShadowFusion` with NaN-safe `torch.where` exact per-pixel fallback, `B5_support_only` & `B6_shuffled_cloud` controls, cross-split `sha256` + footprint checks, artifact path confinement, checkpoint schema gate, `clear_water_retention`, and corrected 15-source `Gbodjo et al. (2026)` literature matrix.
- [x] **E01 (`B1_unet` 3 seeds)**: Trained `B1` at `25%` across `seeds 42, 43, 44` (`val` `0.2681–0.3079`, `test` `0.1995–0.2545`) and `10%/50%/100%` (`seed 42`) on `manifests/cloudsen12_l2a_manifest.parquet`.
- [x] **E02 (`B2_ssl_unet`)**: Formally recorded **Deferred under §7.3 Checkpoint Gate** in `research/experiment_matrix.md` (no verified 6-band L2A MoCo/DeepCluster checkpoint; ImageNet/RGB weights rejected).
- [x] **E03 (`B3`, `B4`, `B5`, `B5_support_only`)**: Completed unweighted (`configs/baseline.yaml`) and weighted+Dice (`w05`) comparisons across `val` (`artifacts/cloudsen12_eval/val_summary.json`, `val_w05_25pct_3seeds.json`) and locked `test` (`artifacts/cloudsen12_eval/locked_test_509_w05.json`).
- [x] **E04 (Label Curves — 10%, 25%, 50%, 100%)**: Completed 36 `w05` runs (`25% × 3 seeds` + `10%/50%/100% × seed 42`) in `artifacts/cloudsen12_runs_w05/` and evaluated both `val` (`val_w05_25pct_3seeds.json`) and `test` (`locked_test_509_w05.json`): `B3_hard_geometry` preserves `+25.9` pts mean `clear_water_retention` on `test` (`47.19%` vs `21.29%`) and `+34.0` pts on `val` (`64.41%` vs `30.37%`), while `B4` matches `B5_support_only`/`B6` on `509×509` (`0.200–0.255` `test`).
- [x] **E05 (Water / Dark Surfaces)**: Evaluated `water_fp_rate` and `clear_water_retention` across `1,062,350` `val` and `411,025` `test` `lc10` water pixels on `509×509`, plus `996,534` `val` / `909,035` `test` water pixels on `2,000×2,000`.
- [x] **E06 (Height Sensitivity)**: Ran 7 validation sweeps in [eval_height_sensitivity.py](scripts/eval_height_sensitivity.py) (`artifacts/cloudsen12_eval/e06_height_sensitivity.json`): `mean_support` varies from `0.145` (`0.5–12 km`) to `0.389` (`0.5–4 km`) while `val_shadow_iou` stays tightly stable (`0.26766–0.26777` across `max`/`mean`/`weighted` and sparse/dense grids).
- [x] **E07 (`B6_wrong_azimuth` & `B6_shuffled_cloud`)**: Evaluated on `509×509` (`val` & `test`) and inside the `2,000×2,000` OOF context study (`val` & `test`).
- [x] **E08 / OOF Context Window Study (Review p.7 & p.9)**:
  - Trained dedicated `2,000×2,000` `B1_unet` weighted+Dice baseline ([baseline_2000_weighted.yaml](configs/baseline_2000_weighted.yaml)): `best_epoch=7`, `val_shadow_iou=0.3042`, `shadow_dice=0.4664`, `accuracy=0.7303` across `32M` val pixels.
  - Ran 3-fold OOF `256/509/2,000` study on `val` (`8` scenes: `B1=0.6788`, `B5_zero_prior=0.7472`, `B4=0.7276 → 0.7873 → 0.7831` with `99.57–99.86%` water retention; `B5_support_only=0.7945/0.7804`, `p=0.736`) in [context_study_2000_oof.json](artifacts/cloudsen12_eval/context_study_2000_oof.json) and locked `test` (`6` scenes: `B1=0.3341`, `B5_zero_prior=0.3343`, `B4=0.3919 → 0.5316 → 0.3343`; `B5_support_only=0.3552/0.3757/0.3647`, `B6_shuffled_cloud=0.3844/0.5219/0.5235`, `p >= 0.196`) in [locked_test_2000_context_oof.json](artifacts/cloudsen12_eval/locked_test_2000_context_oof.json).
- [x] **E09 (CPU Profiling)**: Profiled streaming `509×509` CPU inference in `artifacts/cloudsen12_eval/cpu_profile.json` (`B1`: `323.1 ms/patch`, `1.93M` params; `B4`: `349.0 ms/patch` [+8.0%], `1.93M` params, `11.87 MB` peak Python alloc — down from `37.57 MB` before streaming).
- [x] **External Baselines (`B0_sen2cor_scl` & `external_unetmobv2_v2`)**: Evaluated operational L2A Sen2Cor (`0.1659` val / `0.1827` test at `509×509`; `0.1079` val / `0.0056` test at `2,000×2,000`, `>=99.0%` clear-water retention) and pretrained CloudSEN12+ `unetmobv2_v2` reference (`0.6732`/`0.6390` at `509px`, `0.6599`/`0.7171` at `2,000px`).
- [x] **Locked Test Evaluation**: Executed `scripts/evaluate.py --split test`, `scripts/eval_external_baselines.py --split test`, and `scripts/context_experiment.py --eval-split test` once after locking `val` protocol (`locked_test_509_w05.json`, `locked_test_509_b0.json`, `locked_test_2000_b0.json`, `locked_test_2000_context_oof.json`).

### Phase E — Cleanup, Docs & Publication — **IN PROGRESS**
- [x] Fix minor doc/CLI mismatch in `README.md` (`scripts/evaluate.py` uses `--checkpoints`, whereas `README.md` example previously showed `--models`).
- [x] Add `scripts/run_phase_d.py` batch runner for multi-seed/multi-fraction sweeps and `scripts/eval_external_baselines.py` for `B0` benchmarks.
- [x] Update `README.md` with measured validation & locked-test results, honest negative-control findings, and artifact links.
- [ ] Scale `2,000×2,000` scenes (e.g., 40+ ROIs) & multi-seed OOF sweeps, then prepare 3-minute demo and workshop/conference manuscript (*Soft Geometry Priors for Label-Efficient Sentinel-2 Cloud Shadow Segmentation*).

---

## 3. Recommended Next Tasks (Pick One)

1. **Scale `2,000×2,000` ROIs & GPU Training:**  
   Ingest 40+ full-context Sentinel-2 scenes (`manifests/cloudsen12_l2a_2000_manifest.parquet`) and train multi-seed OOF models on GPU to test whether larger training sets separate `B4_soft_residual` from `B5_support_only` and `B6_shuffled_cloud`.
2. **Pretrain / Acquire Verified 6-Band L2A SSL Encoder (`E02`):**  
   Pretrain a 6-band Sentinel-2 MoCo/DeepCluster encoder passing `verify_and_load_ssl_encoder` so `B2_ssl_unet` can be un-deferred.
3. **3-Minute Demo & Manuscript (`Phase E`):**  
   Package interactive Streamlit/FastAPI demo walkthroughs and write up the negative-control and support-aware findings in the workshop manuscript (*Soft Geometry Priors for Label-Efficient Sentinel-2 Cloud Shadow Segmentation*).

---

## 4. How Big Is the Sentinel-2 Dataset & Which APIs Can We Use?

### A. Sentinel-2 Mission Archive vs. CloudSEN12 Benchmark

| Dataset | Scale / Patch Count | Storage Size | What You Actually Need for ShadowSense |
| :--- | :--- | :--- | :--- |
| **Full Sentinel-2 Global Archive** (L1C + L2A, S-2A/B/C) | Tens of millions of 100 × 100 km tiles | **> 35 PB** (Petabytes) on CDSE | You **never** download the archive; query & stream only required tiles/crops via STAC + COG APIs. |
| **Single Sentinel-2 L2A Tile** (100 × 100 km MGRS) | 13 spectral bands (10m / 20m / 60m) | **~1.0 – 2.0 GB** per full tile (SAFE/COG) | Streaming only the 6 required bands (`B02, B03, B04, B08, B11, B12`) for a 512×512 crop takes **a few MB** via COG range requests. |
| **CloudSEN12 / CloudSEN12+** (Labeled Benchmark) | **~49,400 patches** across **9,880 ROIs** (`10,000` high-quality, `10,000` scribble, `~29,400` unlabeled; `509×509` or padded `512×512` px) | **~246 – 248 GB** packaged (`.taco` chunks on Hugging Face, split in ~20 GB parts; up to ~1 TB raw multi-sensor) | Start with **only the `high` quality subset** (10,000 patches) or stream a **500–2,000 patch dev subset (~5–30 GB)** using `tacoreader` before scaling up. |

### B. Available APIs & Libraries You Can Use

1. **For Labeled Benchmark Data (CloudSEN12 / CloudSEN12+):**
   - **`tacoreader` + Hugging Face (`tacofoundation:cloudsen12-l1c` / `tacofoundation:cloudsen12-l2a` / `isp-uv-es/CloudSEN12Plus`)**:
     - *Best choice for training & `E01`–`E08`.* Supports Python streaming and filtering by split/label-type (`high` vs `scribble`) without downloading the entire ~248 GB repository upfront.
   - **Zenodo (`records/7320147`) / Science Data Bank**:
     - Direct HTTP/REST download of GeoTIFF + STAC metadata archives if you prefer static files over TACO streaming.

2. **For Live / Unlabeled Sentinel-2 Scenes & Independent Water Masks (`E05`, `E08`, SSL, Demo):**
   - **Microsoft Planetary Computer STAC API** (`https://planetarycomputer.microsoft.com/api/stac/v1`, Python `pystac-client` + `planetary-computer`):
     - **Free**, fast STAC search + signed **Cloud-Optimized GeoTIFF (COG)** access on Azure Blob Storage.
     - Lets `rasterio` read only your 6 bands and bounding box via HTTP range requests (no 1–2 GB full-tile downloads).
     - Also hosts **JRC Global Surface Water** and **ESA WorldCover**, which directly solves `E05` (independent water masks).
   - **AWS Earth Search STAC API** (`https://earth-search.aws.element84.com/v1`, `s3://sentinel-cogs`):
     - **Free** public STAC catalog + COG byte-range streaming for Sentinel-2 L2A (no account required).
   - **Copernicus Data Space Ecosystem (CDSE)**:
     - **Free** official EU portal with **STAC API**, **OData API**, **S3 object storage**, **OpenEO**, and **Sentinel Hub Processing API** (free tier monthly quota for server-side band extraction/clipping).
   - **Google Earth Engine (`earthengine-api`)**:
     - **Free** for research/non-commercial use; server-side access to `COPERNICUS/S2_SR_HARMONIZED` and `JRC/GSW1_4/GlobalSurfaceWater` with direct patch/ROI export to GeoTIFF.
