# ShadowSense AI — Project Status, Roadmap & Sentinel-2 Data Guide

> **Last audited:** 2026-12-12  
> **Verification baseline:** `pytest -v` (`21 passed` across unit, CloudSEN12 ingestion, Phase D config/training, & E2E smoke tests).  
> **Purpose:** Track exact completion status across engineering, data, experiments (`E01`–`E09`), and publication so you can pick the next task directly.

---

## 1. Executive Status Summary

| Workstream | Status | Progress | Notes |
| :--- | :--- | :--- | :--- |
| **Core Python Package (`src/shadowsense/`)** | Complete (MVP) | 100% | Data loader, registry, no-wrap solar geometry, U-Net/ResNet18, `ShadowFusion`, masked loss, SSL gate, metrics & ROI bootstrap implemented. |
| **CLI Scripts (`scripts/`)** | Complete | 100% | `ingest_cloudsen12.py`, `audit.py`, `train.py`, `evaluate.py`, `export.py`, `run_phase_d.py`, `profile_cpu.py` implemented and verified. |
| **Automated Test Suite (`tests/`)** | Passing | 21 / 21 | All §9 invariants + CloudSEN12 ingestion + Phase D setup tests pass (`pytest -v`). |
| **Local Service & UI (`api/`, `dashboard/`)** | Complete (Prototype) | 100% | FastAPI §6 endpoints and Streamlit §8 inspection dashboard implemented and wired to shared inference service. |
| **Synthetic Smoke Pipeline (`artifacts/`)** | Complete | 100% | 16 synthetic 128×128 patches (`data_cache/smoke`), `B1` & `B4` smoke checkpoints, `registry.db`, and GeoTIFF exports generated. |
| **Real Dataset Ingestion (CloudSEN12)** | **Complete (Starter Subset)** | 100% | **250 real `509×509` CloudSEN12 L2A patches** (50 ROIs: 30 train / 10 val / 10 test, `494.46 MB`) + `lc10` water masks ingested into `manifests/cloudsen12_l2a_manifest.parquet`. |
| **Experiment Matrix (`E01`–`E09`)** | **In Progress (Seed 42 Val)** | 45% | Seed-42 validation runs complete for `B1` (25% & 100%), `B3`/`B5`/`B6` (25%), `B4` (25% & 100%), `lc10` water FP (`E05`), and CPU profile (`E09`). Multi-seed & `test` eval pending. |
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
- [x] Run `scripts/audit.py` on `manifests/cloudsen12_l2a_manifest.parquet` (`250` patches / `50` ROIs: `150 train`, `50 val`, `50 test`, `494.46 MB`, zero ROI/acquisition overlap, synced to `artifacts/cloudsen12_registry.db`).
- [ ] *(Optional)* Scale subset beyond 50 ROIs (e.g., `--max-train-rois 120 --max-val-rois 40 --max-test-rois 40`) and visually inspect real CloudSEN12 patches + projected priors in `dashboard/app.py`.

### Phase D — Controlled Experiments `E01`–`E09` (Blueprint Weeks 4, 6, 7, 8) — **IN PROGRESS**
- [x] **Phase D Setup & Tooling**: Added [configs/hard_geometry.yaml](configs/hard_geometry.yaml), [configs/zero_prior.yaml](configs/zero_prior.yaml), [configs/wrong_azimuth.yaml](configs/wrong_azimuth.yaml), [scripts/run_phase_d.py](scripts/run_phase_d.py), [scripts/profile_cpu.py](scripts/profile_cpu.py), eval-only zero-param path in [scripts/train.py](scripts/train.py), and [tests/test_phase_d_setup.py](tests/test_phase_d_setup.py).
- [x] **E01 (`B1_unet` seed 42)**: Trained `B1` at `25%` (`shadow_iou=0.2681`, `miou=0.3883`, `best_epoch=10`) and `100%` (`shadow_iou=0.2699`, `miou=0.4033`, `best_epoch=12`) on `manifests/cloudsen12_l2a_manifest.parquet`; still need `>= 3` seeds.
- [ ] **E02 (`B2_ssl_unet`)**: Acquire or pretrain a verified 6-band Sentinel-2 SSL checkpoint (MoCo/DeepCluster) passing `verify_and_load_ssl_encoder`, or formally record deferral under §7.3 Checkpoint Gate.
- [x] **E03 (`B3`, `B4`, `B5` seed 42 val)**: Completed `25%` validation runs (`B3_hard_geometry=0.2291`, `B4_soft_residual=0.2669`, `B5_zero_prior=0.2670`) + `100%` `B4` (`0.2667`). *Diagnostic finding:* `B3` drops recall (`0.4628 → 0.3729`), while frozen `B4` with unweighted CE barely moves from `B1` (`epoch 1`); joint `B4` fine-tuning and class-weighted CE + Dice remain to be tested on `val`.
- [ ] **E04 (Label Curves)**: Add `10%` and `50%` budgets and run across `>= 3` seeds (only `25%` and `100%` at `seed=42` run so far).
- [x] **E05 (Water / Dark Surfaces, seed 42 val)**: Evaluated `water_fp_rate` across `1,062,350` `lc10` water pixels (`B1_25%=0.6040`, `B1_100%=0.5914`, `B3_25%=0.5180`, `B4_25%=0.6034`) in `artifacts/cloudsen12_eval/val_summary.json`.
- [ ] **E06 (Height Sensitivity)**: Sweep `heights_m` bounds on validation (`0.5–8 km` vs narrower/wider ranges).
- [x] **E07 (`B6_wrong_azimuth` seed 42 val)**: Completed `B6_wrong_azimuth` (`25%` `shadow_iou=0.2668`); missing solar-angle fallback evaluation on real validation patches pending.
- [ ] **E08 (Generalization & Borders)**: Evaluate regional holdout + off-patch cloud border subsets (partial-context recall).
- [x] **E09 (CPU Profiling)**: Profiled `509×509` CPU inference in `artifacts/cloudsen12_eval/cpu_profile.json` (`B1`: `682.8 ms/patch`, `1.93M` params; `B4`: `724.0 ms/patch` [+6.0%], `1.93M` params, `37.57 MB` peak Python alloc).
- [ ] **External Baselines (`B0` / CloudS2Mask)**: Optional comparison against Sen2Cor (`cloudmask_sen2cor` in `cloudsen12-extra`) / Fmask 5 / CloudS2Mask on matching ROIs.
- [ ] **Locked Test Evaluation**: Freeze hyperparameters & thresholds on validation, then run `scripts/evaluate.py --split test` once.

### Phase E — Cleanup, Docs & Publication (Blueprint Week 10)
- [x] Fix minor doc/CLI mismatch in `README.md` (`scripts/evaluate.py` uses `--checkpoints`, whereas `README.md` example previously showed `--models`).
- [x] Add `scripts/run_phase_d.py` batch runner for multi-seed/multi-fraction sweeps.
- [ ] Update `README.md` with real measured results, failure cases, and final artifact links.
- [ ] Prepare 3-minute demo and workshop/conference manuscript (*Soft Geometry Priors for Label-Efficient Sentinel-2 Cloud Shadow Segmentation*).

---

## 3. Recommended Next Tasks (Pick One)

1. **Best Immediate Task — Improve `B1`/`B4` Loss & Joint Fusion on Validation (`Phase D`, `E03`):**  
   Test `use_class_weights: true` + `dice_weight: 0.5` and/or `freeze_backbone: false` (joint `B4` fine-tuning) on `val`, since seed-42 validation showed unweighted CE with a frozen `B1` backbone left `B4` (`0.2669`) and `water_fp_rate` (`0.6034`) virtually unchanged from `B1` (`0.2681`, `0.6040`).
2. **Multi-Seed Label Curve (`E04`):**  
   Run `scripts/run_phase_d.py --seeds 42 43 44 --fractions 0.10 0.25 0.50 1.0 --variants B1 B3 B4 B5 B6` once the training recipe is tuned on validation (or scale CloudSEN12 ROIs first).
3. **Height Sweep, Border Subset & SSL Decision (`E06`, `E08`, `E02`):**  
   Run validation `heights_m` sensitivity sweep (`E06`), off-patch cloud border stratification (`E08`), and record SSL checkpoint gate status (`E02`), then open the locked `test` split once.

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
