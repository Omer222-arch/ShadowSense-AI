# ShadowSense AI — Project Status, Roadmap & Sentinel-2 Data Guide

> **Last audited:** 2026-12-26 (`ShadowSense_AI_Engineering_Review.pdf` & `ShadowSense_AI_Build_Audit.pdf`)  
> **Verification baseline:** `pytest -v` (`30 passed, 0 failed`) + `docs/shadowsense_water_audit.py` (`6 tests OK`).  
> **Documentation:** [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | [RESEARCH_AND_EVALUATION_DOSSIER.md](RESEARCH_AND_EVALUATION_DOSSIER.md) | [Audit Verification](research/pdf_compliance_verification.md) | [requirements.lock](requirements.lock)

---

## 1. Executive Status Summary

| Workstream | Status | Progress | Notes |
| :--- | :--- | :--- | :--- |
| **Core Python Package (`src/shadowsense/`)** | Complete (Audit-Hardened) | 100% | Bounded-memory streaming `prior_with_support`, support-aware NaN-safe `ShadowFusion`, exact 4×4 `compute_water_report`, cross-UTM WGS84 bbox/hash checks, `Window` TACO unpadding, `block_shuffle_cloud_map`, path confinement. |
| **CLI Scripts (`scripts/`)** | Complete | 100% | `ingest_cloudsen12.py`, `audit.py`, `train.py`, `evaluate.py`, `export.py`, `run_phase_d.py`, `run_audit_p1.py`, `profile_cpu.py`, `context_experiment.py`, `generate_figures.py`, `demo.py` verified. |
| **Automated Test Suite (`tests/`)** | Passing | 30 / 30 | §9 invariants + Review physics/357-shift/NaN-safety/security + Build Audit 4×4 water/cross-UTM/SCL/clean-dir rebuild tests (`pytest -v` + `6` tests in `shadowsense_water_audit.py`). |
| **Local Service & UI (`api/`, `dashboard/`)** | Complete (Prototype) | 100% | FastAPI §6 endpoints (returning shape, transform, product, context coverage, checksum) and Streamlit §8 inspection dashboard (with `support` & `clear_water_retention`). |
| **Synthetic Smoke Pipeline (`artifacts/`)** | Complete | 100% | 16 synthetic 128×128 patches (`data_cache/smoke`), `B1` & `B4` smoke checkpoints, `registry.db`, and GeoTIFF exports generated. |
| **Real Dataset Ingestion (CloudSEN12+)** | **Complete (509 & 2000 Subsets)** | 100% | **250 `509×509` patches** (50 ROIs, `494.46 MB`) in `manifests/cloudsen12_l2a_manifest.parquet` + **26 `2,000×2,000` scenes** (`104M` px, 26 ROIs) in `manifests/cloudsen12_l2a_2000_manifest.parquet`. |
| **Experiment Matrix (`E01`–`E09`, `P0`–`P2` & Context)** | **Complete (Audit Re-scored)** | 100% | Seed `42, 43, 44` `509×509` (`val` & locked `test`), `P1` recall-matched & fallback isolation, `B0` SCL audit, `E05`/`E06`/`E09`, and leak-free `selection_split="val"` 3-fold OOF `256/509/2,000` context study complete. |
| **Publication & Demo Package** | **Complete** | 100% | `README.md`, `RESEARCH_AND_EVALUATION_DOSSIER.md`, `HOW_IT_WORKS.md`, `research/manuscript_draft.md`, `fig1..fig4.png`, `demo_b1_vs_b3_509.png`, and `requirements.lock` updated. |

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
- [x] **E03 (`B3`, `B4`, `B5`, `B5_support_only`) + `P1` Isolation (`scripts/run_audit_p1.py`)**: Completed unweighted (`configs/baseline.yaml`) and weighted+Dice (`w05`) comparisons + recall-matched `B1`, wrong-azimuth, shuffled-cloud, exact fallback (`0.0` diff), and `B4` residual diagnostics across `val` (`val_w05_25pct_3seeds.json`, `p1_diagnostics.json`) and locked `test` (`locked_test_509_w05.json`).
- [x] **E04 (Label Curves — 10%, 25%, 50%, 100%)**: Completed 36 `w05` runs (`25% × 3 seeds` + `10%/50%/100% × seed 42`) evaluated under exact 4×4 `clear_water_retention`: `B3_hard_geometry` preserves `+26.4` pts on `test` (`34.12%` vs `7.69%`) and `+53.6` pts on `val` (`54.10%` vs `0.47%`), beating recall-matched `B1` and corrupted-direction controls across every seed.
- [x] **E05 (Water / Dark Surfaces)**: Audited with exact 4×4 water confusion (`m[CLEAR,CLEAR]/m[CLEAR].sum()`) across `509×509` (`1.06M` val / `411k` test water px) and `2,000×2,000` (`19,750` val central clear-water px; `0` test central clear-water px -> `CWR = None`).
- [x] **E06 (Height Sensitivity)**: Ran 7 validation sweeps in [eval_height_sensitivity.py](scripts/eval_height_sensitivity.py) (`artifacts/cloudsen12_eval/e06_height_sensitivity.json`): `mean_support` varies from `0.145` (`0.5–12 km`) to `0.389` (`0.5–4 km`) while `val_shadow_iou` stays tightly stable (`0.26766–0.26777` across `max`/`mean`/`weighted` and sparse/dense grids).
- [x] **E07 (`B6_wrong_azimuth`, `B6_shuffled_cloud` & `B6_block_shuffled`)**: Evaluated on `509×509` (`val` & `test`) and inside the `2,000×2,000` OOF context study (`val` & `test`).
- [x] **E08 / Leak-Free OOF Context Window Study (`selection_split="val"`)**:
  - Dedicated `2,000×2,000` `B1_unet` weighted+Dice baseline ([baseline_2000_weighted.yaml](configs/baseline_2000_weighted.yaml)): `best_epoch=7`, `val_shadow_iou=0.3042`.
  - 3-fold OOF `256/509/2,000` study with validation-only selection, `B6_block_shuffled`, and leave-one-scene-out sensitivity: on `val` (`8` scenes, `19,750` ref clear water), `B1=0.6788` (`64.65%` CWR), `B4=0.7276 → 0.7873 → 0.7831` (`71.92%` CWR), `B5_support_only=0.7945/0.7804`, `p >= 0.736` ([context_study_2000_oof.json](artifacts/cloudsen12_eval/context_study_2000_oof.json)). On locked `test` (`6` scenes, `0` central ref clear water -> `CWR = None`), `B1=0.3341`, `B4=0.3919 → 0.4434 (509px) → 0.0114 (2k)`, while controls `B5_support_only` (`0.3552/0.3757/0.0816`), `B6_shuffled_cloud` (`0.3844/0.3871/0.3626`), and `B6_block_shuffled` (`0.3873/0.3784/0.2984`) still match/beat `B4` (`p >= 0.196`) ([locked_test_2000_context_oof.json](artifacts/cloudsen12_eval/locked_test_2000_context_oof.json)).
- [x] **E09 (CPU Profiling)**: Profiled streaming `509×509` CPU inference in `artifacts/cloudsen12_eval/cpu_profile.json` (`B1`: `323.1 ms/patch`, `1.93M` params; `B4`: `349.0 ms/patch` [+8.0%], `1.93M` params, `11.87 MB` peak Python alloc — down from `37.57 MB` before streaming).
- [x] **External Baselines (`B0_sen2cor_scl` & `external_unetmobv2_v2`)**: Audited with native `SCL∈{0,1}→IGNORE` (`0.1659` val / `0.1827` test at `509×509`, `91.70%/98.41%` CWR; `0.1079` val / `0.0056` test at `2,000×2,000`, `92.58%/96.71%` CWR) and non-independent `unetmobv2_v2` reference (`0.6732`/`0.6390` at `509px`, `0.6599`/`0.7171` at `2,000px`).
- [x] **Locked Test Evaluation**: Executed `scripts/evaluate.py --split test`, `scripts/eval_external_baselines.py --split test`, and `scripts/context_experiment.py --eval-split test` once after locking `val` protocol (`locked_test_509_w05.json`, `locked_test_509_b0.json`, `locked_test_2000_b0.json`, `locked_test_2000_context_oof.json`).

### Phase E — Cleanup, Docs & Publication — **COMPLETE (Post-Audit)**
- [x] Fix minor doc/CLI mismatch in `README.md` (`scripts/evaluate.py` uses `--checkpoints`, whereas `README.md` example previously showed `--models`).
- [x] Add `scripts/run_phase_d.py` (with hash-verified atomic resume + `--sampling-seed` separation), `scripts/run_audit_p1.py`, `scripts/eval_external_baselines.py`, `scripts/generate_figures.py`, `scripts/demo.py`, and pinned `requirements.lock` (`80` packages).
- [x] Update `README.md`, `RESEARCH_AND_EVALUATION_DOSSIER.md`, `HOW_IT_WORKS.md`, `plan.md`, and `research/pdf_compliance_verification.md` with exact 4×4 water retention, P0/P1/P2 audit fixes, seed-separated `sampling_seed=42` (`42/43/44`) results, cropped-source-cloud `P1` evidence, leak-free `selection_split="val"` 2k OOF results, and honest negative-control findings.
- [x] Reproduce Phase E figures (`artifacts/figures/fig1..fig6.png`), fresh `25`-ROI confirmatory holdout (`fresh_holdout_25rois_eval.json`: `B3` `48.68%` CWR / `0.2656` IoU vs `B1_matched` `3.02%` / `0.2349`), `100 m` `E06` discretization sweep (`0.3688` IoU), pixel/budget tables (`budget_counts.json`), dual-side `B1` vs `B3` demo (`demo_b1_vs_b3_509.png`), and workshop manuscript draft ([research/manuscript_draft.md](research/manuscript_draft.md)).
- [ ] *(External GPU / Data Scale Follow-up)* Scale `2,000×2,000` scenes (40+ ROIs) & multi-seed OOF sweeps on GPU, or pretrain a verified 6-band SSL encoder (`E02`).

---

## 3. Recommended Next Tasks (Pick One)

1. **Scale `2,000×2,000` ROIs & GPU Training:**  
   Ingest 40+ full-context Sentinel-2 scenes (`manifests/cloudsen12_l2a_2000_manifest.parquet`) and train multi-seed OOF models on GPU to test whether larger training sets separate `B4_soft_residual` from `B5_support_only` and `B6_shuffled_cloud`.
2. **Pretrain / Acquire Verified 6-Band L2A SSL Encoder (`E02`):**  
   Pretrain a 6-band Sentinel-2 MoCo/DeepCluster encoder passing `verify_and_load_ssl_encoder` so `B2_ssl_unet` can be un-deferred.
3. **Commit & Push Post-Audit Engineering, Re-evaluation & Publication Deliverables:**  
   Optionally commit and push all `P0`/`P1`/`P2` Build Audit fixes, regenerated metrics/figures, `requirements.lock`, and updated documentation when ready.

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
