# ShadowSense AI — Project Status, Roadmap & Sentinel-2 Data Guide

> **Last audited:** 2026-12-11  
> **Verification baseline:** `pytest -v` (`19 passed` across unit, CloudSEN12 ingestion, & E2E smoke tests).  
> **Purpose:** Track exact completion status across engineering, data, experiments (`E01`–`E09`), and publication so you can pick the next task directly.

---

## 1. Executive Status Summary

| Workstream | Status | Progress | Notes |
| :--- | :--- | :--- | :--- |
| **Core Python Package (`src/shadowsense/`)** | Complete (MVP) | 100% | Data loader, registry, no-wrap solar geometry, U-Net/ResNet18, `ShadowFusion`, masked loss, SSL gate, metrics & ROI bootstrap implemented. |
| **CLI Scripts (`scripts/`)** | Complete | 100% | `ingest_cloudsen12.py`, `audit.py`, `train.py`, `evaluate.py`, `export.py` implemented and verified. |
| **Automated Test Suite (`tests/`)** | Passing | 19 / 19 | All §9 invariants + 3 CloudSEN12 ingestion tests pass (`pytest -v`). |
| **Local Service & UI (`api/`, `dashboard/`)** | Complete (Prototype) | 100% | FastAPI §6 endpoints and Streamlit §8 inspection dashboard implemented and wired to shared inference service. |
| **Synthetic Smoke Pipeline (`artifacts/`)** | Complete | 100% | 16 synthetic 128×128 patches (`data_cache/smoke`), `B1` & `B4` smoke checkpoints, `registry.db`, and GeoTIFF exports generated. |
| **Real Dataset Ingestion (CloudSEN12)** | **Complete (Starter Subset)** | 100% | **250 real `509×509` CloudSEN12 L2A patches** (50 ROIs: 30 train / 10 val / 10 test, `494.46 MB`) + `lc10` water masks ingested into `manifests/cloudsen12_l2a_manifest.parquet`. |
| **Experiment Matrix (`E01`–`E09`)** | **Not Started (Real Data)** | 0% | Smoke metrics exist only as plumbing proof (`shadow_iou = 0.0` on tiny 16-patch synthetic set). Zero real CloudSEN12 runs yet. |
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

### Phase D — Controlled Experiments `E01`–`E09` (Blueprint Weeks 4, 6, 7, 8)
- [ ] **E01 (`B1_unet`)**: Train repeatable `B1` validation baseline on real CloudSEN12 (`100%` and `25%` ROI budgets, `>= 3` seeds).
- [ ] **E02 (`B2_ssl_unet`)**: Acquire or pretrain a verified 6-band Sentinel-2 SSL checkpoint (MoCo/DeepCluster) passing `verify_and_load_ssl_encoder`, or formally record deferral under §7.3 Checkpoint Gate.
- [ ] **E03 (`B3`, `B4`, `B5`)**: Train & compare `B3_hard_geometry`, `B4_soft_residual` (frozen `B1` + joint fine-tune check), and `B5_zero_prior` parameter-count control on validation. (Add dedicated YAML configs `configs/hard_geometry.yaml`, `configs/zero_prior.yaml`, `configs/wrong_azimuth.yaml` for reproducibility.)
- [ ] **E04 (Label Curves)**: Run nested `10%`, `25%`, `50%`, `100%` ROI training budgets across `>= 3` seeds for `B1` vs `B4` (primary endpoint: `25%` shadow IoU).
- [ ] **E05 (Water / Dark Surfaces)**: Evaluate water false-positive rate on independent water-occurrence subset.
- [ ] **E06 (Height Sensitivity)**: Sweep `heights_m` bounds on validation (`0.5–8 km` vs narrower/wider ranges).
- [ ] **E07 (Negative Controls)**: Run `B6_wrong_azimuth` (+180° offset) and missing solar-angle fallback checks on real validation patches.
- [ ] **E08 (Generalization & Borders)**: Evaluate regional holdout + off-patch cloud border subsets (partial-context recall).
- [ ] **E09 (CPU Profiling)**: Add a benchmark script (e.g., `scripts/profile_cpu.py`) measuring latency (ms/patch) and peak RAM for `B1` vs `B4`.
- [ ] **External Baselines (`B0` / CloudS2Mask)**: Optional comparison against Fmask 5 / Sen2Cor / CloudS2Mask outputs on matching test ROIs.
- [ ] **Locked Test Evaluation**: Freeze hyperparameters & thresholds, run `scripts/evaluate.py --split test` once, and generate final ROI-bootstrap tables.

### Phase E — Cleanup, Docs & Publication (Blueprint Week 10)
- [x] Fix minor doc/CLI mismatch in `README.md` (`scripts/evaluate.py` uses `--checkpoints`, whereas `README.md` example previously showed `--models`).
- [ ] Add `scripts/` batch runner or Makefile/PowerShell runner for `E01`–`E09` multi-seed sweeps.
- [ ] Update `README.md` with real measured results, failure cases, and final artifact links.
- [ ] Prepare 3-minute demo and workshop/conference manuscript (*Soft Geometry Priors for Label-Efficient Sentinel-2 Cloud Shadow Segmentation*).

---

## 3. Recommended Next Tasks (Pick One)

1. **Best Immediate Task — Real Baseline Training & `E01`/`E03`/`E04` Setup (`Phase D`):**  
   Run `B1_unet` (`configs/baseline.yaml`) and `B4_soft_residual` (`configs/hybrid.yaml` with frozen `B1` checkpoint) on `manifests/cloudsen12_l2a_manifest.parquet` (starting with `25%` and `100%` ROI fractions) to establish real CloudSEN12 validation metrics.
2. **Quick Engineering Polish (`30 mins`):**  
   Add dedicated YAML configs for ablation controls (`B3_hard_geometry`, `B5_zero_prior`, `B6_wrong_azimuth`), add `scripts/profile_cpu.py` (`E09`), and visually inspect real CloudSEN12 predictions in `dashboard/app.py`.
3. **Scale Dataset / External Holdouts (`Optional`):**  
   Re-run `scripts/ingest_cloudsen12.py` with higher ROI counts (it resumes from cache) or add a Planetary Computer STAC connector for held-out regional Sentinel-2 scenes (`E08`).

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
