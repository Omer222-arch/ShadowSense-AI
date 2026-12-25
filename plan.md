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

### Phase D — Controlled Experiments `E01`–`E09` & Review Upgrades — **IN PROGRESS**
- [x] **Engineering Review Architecture & Security Upgrades**: Implemented bounded-memory streaming `prior_with_support` (`91.55 MiB` vs `503.54 MiB` stacked at `2,000×2,000`, `max_abs_diff=0.0`), 8-channel support-aware `ShadowFusion` with NaN-safe `torch.where` exact per-pixel fallback, `B5_support_only` & `B6_shuffled_cloud` controls, cross-split `sha256` + footprint checks, artifact path confinement, checkpoint schema gate, `clear_water_retention`, and corrected 15-source `Gbodjo et al. (2026)` literature matrix.
- [x] **E01 (`B1_unet` seed 42)**: Trained `B1` at `25%` (`shadow_iou=0.2681`, `miou=0.3883`, `best_epoch=10`) and `100%` (`shadow_iou=0.2699`, `miou=0.4033`, `best_epoch=12`) on `manifests/cloudsen12_l2a_manifest.parquet`; still need `>= 3` seeds.
- [ ] **E02 (`B2_ssl_unet`)**: Acquire or pretrain a verified 6-band Sentinel-2 SSL checkpoint (MoCo/DeepCluster) passing `verify_and_load_ssl_encoder`, or formally record deferral under §7.3 Checkpoint Gate.
- [x] **E03 (`B3`, `B4`, `B5`, `B5_support_only` seed 42 val)**: Completed support-aware `25%` validation runs (`B3_hard_geometry=0.2681`, `B4_soft_residual=0.2677`, `B5_support_only=0.2677`, `B5_zero_prior=0.2672`). *Key result:* Adding `support > 0` gating lifted `B3` from `0.2291 → 0.2681` (`recall 0.3729 → 0.4628`).
- [ ] **E04 (Label Curves)**: Add `10%` and `50%` budgets and run across `>= 3` seeds (only `25%` and `100%` at `seed=42` run so far).
- [x] **E05 (Water / Dark Surfaces, seed 42 val)**: Evaluated `water_fp_rate` and `clear_water_retention` across `1,062,350` `lc10` water pixels (`B1_25%`: `60.40%` FP / `39.60%` retention; `B1_100%`: `59.14%` FP / `40.86%` retention; `B4_25%`: `60.37%` FP / `39.63%` retention) in `artifacts/cloudsen12_eval/val_summary.json`.
- [x] **E06 (Height Sensitivity)**: Ran 7 validation sweeps in [eval_height_sensitivity.py](scripts/eval_height_sensitivity.py) (`artifacts/cloudsen12_eval/e06_height_sensitivity.json`): `mean_support` varies from `0.145` (`0.5–12 km`) to `0.389` (`0.5–4 km`) while `val_shadow_iou` stays tightly stable (`0.26766–0.26777` across `max`/`mean`/`weighted` and sparse/dense grids).
- [x] **E07 (`B6_wrong_azimuth` & `B6_shuffled_cloud` seed 42 val)**: Completed on `509×509` (`0.2676`, `0.2677`) and inside the `2,000×2,000` OOF context study.
- [x] **E08 / OOF Context Window Study (Review p.7 & p.9)**:
  - Trained dedicated `2,000×2,000` `B1_unet` weighted+Dice baseline ([baseline_2000_weighted.yaml](configs/baseline_2000_weighted.yaml)): `best_epoch=7`, `val_shadow_iou=0.3042`, `shadow_dice=0.4664`, `accuracy=0.7303` across `32M` val pixels.
  - Ran 3-fold OOF `256/509/2,000` study ([context_study_2000_oof.json](artifacts/cloudsen12_eval/context_study_2000_oof.json)) on fixed central `256×256` val targets (`8` scenes, `60` OOF train targets): `B1`=`0.6788` (`clear_water_retention=88.72%`), `B5_zero_prior`=`0.7472` (`98.70%`), `B4`=`0.7276` (`256px`) → `0.7873` (`509px`, `99.86%` water retention) → `0.7831` (`2,000px`, `99.57%` water retention). However, `B5_support_only` (`0.7945` at `509px`, `0.7804` at `2,000px`) and `B6_wrong_azimuth` (`0.7890` at `2,000px`) match `B4` within bootstrap uncertainty (`p=0.736`), showing gains over `B5_zero_prior` come primarily from spatial `support` / boundary context rather than directional cloud alignment alone.
- [x] **E09 (CPU Profiling)**: Profiled streaming `509×509` CPU inference in `artifacts/cloudsen12_eval/cpu_profile.json` (`B1`: `323.1 ms/patch`, `1.93M` params; `B4`: `349.0 ms/patch` [+8.0%], `1.93M` params, `11.87 MB` peak Python alloc — down from `37.57 MB` before streaming).
- [ ] **External Baselines (`B0` / CloudS2Mask)**: Optional comparison against Sen2Cor (`cloudmask_sen2cor` in `cloudsen12-extra`) / Fmask 5 / CloudS2Mask on matching ROIs.
- [ ] **Locked Test Evaluation**: Freeze hyperparameters & thresholds on validation, then run `scripts/evaluate.py --split test` once.

### Phase E — Cleanup, Docs & Publication (Blueprint Week 10)
- [x] Fix minor doc/CLI mismatch in `README.md` (`scripts/evaluate.py` uses `--checkpoints`, whereas `README.md` example previously showed `--models`).
- [x] Add `scripts/run_phase_d.py` batch runner for multi-seed/multi-fraction sweeps.
- [ ] Update `README.md` with real measured results, failure cases, and final artifact links.
- [ ] Prepare 3-minute demo and workshop/conference manuscript (*Soft Geometry Priors for Label-Efficient Sentinel-2 Cloud Shadow Segmentation*).

---

## 3. Recommended Next Tasks (Pick One)

1. **Best Immediate Task — Multi-Seed `509×509` & `2,000×2,000` Curves (`E04`, `>= 3` Seeds):**  
   Run `scripts/run_phase_d.py --seeds 42 43 44 --fractions 0.10 0.25 0.50 1.0` (with weighted+Dice configs) and multi-seed OOF `context_experiment.py` to test whether scaling `2,000×2,000` ROIs (e.g., 40+ scenes) separates `B4` from `B5_support_only` and `B6_wrong_azimuth`.
2. **External Baselines (`B0` Sen2Cor / CloudS2Mask) & `E02` SSL Gate Decision:**  
   Compare `cloudmask_sen2cor` / `cloudmask_unetmobv2_v2` from `tacofoundation:cloudsen12-extra` on matching ROIs and record `E02` SSL deferral or compatible 6-band SSL weights.
3. **Locked Test Evaluation & Manuscript (`Phase E`):**  
   Freeze hyperparameters & thresholds on validation, run `scripts/evaluate.py --split test` and `context_experiment.py --eval-split test` once, then update `README.md` with final tables and draft the workshop paper.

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
