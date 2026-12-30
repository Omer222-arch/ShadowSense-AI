# ShadowSense AI — Complete Project Status, Oversight & Re-Execution Plan

> **Last audited:** 2026-12-30 (`ShadowSense_AI_Progress_Review.pdf` diagnostics executed via [scripts/run_progress_review_checks.py](scripts/run_progress_review_checks.py) → [progress_review_diagnostics.json](artifacts/cloudsen12_eval/progress_review_diagnostics.json))  
> **Verification baseline:** `pytest -v` (`30 passed, 0 failed`) + `docs/shadowsense_water_audit.py` (`6 tests OK`).  
> **Documentation:** [Expert Project Audit](PROJECT_AUDIT.md) | [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | [RESEARCH_AND_EVALUATION_DOSSIER.md](RESEARCH_AND_EVALUATION_DOSSIER.md) | [Engineering & Audit Verification](research/pdf_compliance_verification.md) | [Manuscript Draft](research/manuscript_draft.md) | [requirements.lock](requirements.lock)

---

## 1. Executive Status Summary (All Project Workstreams)

| Workstream | Status | Progress | Current State on Disk |
| :--- | :--- | :---: | :--- |
| **Core Package (`src/shadowsense/`)** | **Complete (Audit-Hardened)** | 100% | `16` Python modules (`data/`, `geometry/`, `models/`, `evaluation/`, `inference.py`) verified by unit & E2E tests. |
| **Configs (`configs/`)** | **Complete** | 100% | `9` YAML experiment configs covering `B1` (`509` & `2k` weighted), `B2` (SSL gated), `B3`, `B4`, `B5`, `B5_support`, `B6`, `B6_shuffled`. |
| **CLI Scripts (`scripts/`)** | **Complete** | 100% | `15` scripts: `ingest_cloudsen12.py`, `audit.py`, `train.py`, `evaluate.py`, `export.py`, `run_phase_d.py`, `run_audit_p1.py`, `eval_external_baselines.py`, `eval_height_sensitivity.py`, `eval_fresh_holdout.py`, `context_experiment.py`, `profile_cpu.py`, `generate_figures.py`, `demo.py`, `verify_clean_rebuild.py`. |
| **Local API & UI (`api/`, `dashboard/`)** | **Complete (Prototype)** | 100% | FastAPI §6 inference/artifact service (`api/app.py`, `2` files) + Streamlit inspection app (`dashboard/app.py`) sharing `shadowsense.inference`. |
| **Automated Tests (`tests/` & `docs/`)** | **Passing** | 30 / 30 | `6` test modules (`30` pytest tests passing) + `docs/shadowsense_water_audit.py` (`6` unit audit tests passing). |
| **Datasets & Manifests (`manifests/`)** | **Complete (`509`, `2k`, Holdouts)** | 100% | `5` manifests: `smoke` (`16` patches), `509×509` pilot (`50` ROIs / `250` patches), `2,000×2,000` (`26` ROIs / `104M` px), `25`-ROI fresh holdout (`125` patches), `15`-ROI `E06` confirmation holdout (`75` patches). |
| **Experiments & Audits (`E01`–`E09`, `P0`–`P2`)** | **Complete for Local CPU Scope** | 95% | All active evaluation/OOF/CPU-profile/budget JSONs refreshed with `provenance`, cold clean-directory rebuild verified, plus out-of-sample `100 m` `E06` confirmation on `15` new ROIs completed. **Remaining GPU-scale follow-ups in §4.** |
| **Figures, Demo & Docs (`artifacts/figures/`)** | **Complete** | 100% | `9` PNGs (`fig1..fig6.png`, `demo_b1_vs_b3_509.png`, `demo_real_509.png`, `demo_walkthrough.png`) + all `5` Markdown docs & `requirements.lock` (`80` pkgs). |

---

## 2. Complete Inventory: What Has Been Built Across Every Aspect

### A. Core Python Library (`src/shadowsense/`)
1. **Data Pipeline (`data/cloudsen12.py`, `data/loader.py`, `data/registry.py`):**
   - Exact 6-band L2A (`1,2,3,7,10,11`) & L1C (`1,2,3,7,11,12`) band extraction for `B02, B03, B04, B08, B11, B12`.
   - Verified CloudSEN12+ bottom/right zero-padding stripping via `Window(0, 0, crop_w, crop_h)` + `src.window_transform` (`512→509`, `2048→2000`, `0` padding pixels retained); nodata (`65535` / non-finite) mapped to `IGNORE = 255`; ESA WorldCover `lc10 == 80` extracted solely as evaluation water masks.
   - Strict split isolation (`verify_split_integrity`) enforcing unique `patch_id`, lowercase 64-char `sha256`, no `roi_id` / `acquisition_id` / `sha256` leakage (`--require-acquisition-id`), cross-UTM WGS84 (`EPSG:4326`) bounding-box intersection check in `audit.py`, deterministic nested ROI sampling (`nested_train_groups`), SQLite `ExperimentRegistry`, and `collect_run_provenance` (`code_revision`, `manifest_digest`, `subset_ids`, `transforms`, `seed`, `sampling_seed`).
2. **Physics Projection & Controls (`geometry/projection.py`):**
   - CRS-aware & non-square/rotated `Affine` displacement (`compute_displacement_pixels`), zero-padded non-wrapping shifts (`shift`), and $O(H \cdot W)$ streaming `prior_with_support` (`91.55 MiB` vs `503.54 MiB` stacked at `2,000×2,000`, `max_abs_diff = 0.0`).
   - Controls: missing/invalid-angle zero fallback (`prior_batch`), pixel permutation (`shuffle_cloud_map`), and `16×16` block permutation (`block_shuffle_cloud_map`).
3. **Models, Fusion & Losses (`models/unet.py`, `models/fusion.py`, `models/losses.py`, `models/ssl.py`):**
   - `UNet` (`1,927,972` params) & `ResNet18UNet` (`3,549,796` params); zero-initialized 8-channel `ShadowFusion` (`1,185` params) modifying only shadow logits with NaN-safe `torch.where` exact baseline fallback (`max_abs_diff = 0.0` wherever `available == 0` or `support == 0`).
   - Masked cross-entropy + soft Dice loss (`MaskedSegmentationLoss`, `compute_class_weights`) and §7.3 SSL gate (`verify_and_load_ssl_encoder`) rejecting mismatched bands/scales or ImageNet weights.
4. **Evaluation & Statistical Inference (`evaluation/metrics.py`, `evaluation/bootstrap.py`):**
   - Exact 4×4 `ConfusionAccumulator` tracking `global_confusion_4x4`, `water_confusion_4x4`, `per_roi` (`all` & `water`), `invalid_predictions`, `clear_water_retention = m[CLEAR, CLEAR] / m[CLEAR].sum()` (`None` if zero clear water), `clear_water_lost_to_shadow`, `clear_water_lost_to_cloud`, and `paired_roi_bootstrap`.
5. **Serving & UI (`inference.py`, `api/app.py`, `dashboard/app.py`):**
   - Shared `run_patch_inference` (`MAX_RASTER_DIM = 4096`), GeoTIFF + `meta-{run_id}.json` exports (`checkpoint_sha256`, `config_sha256`, `context_coverage`, `zero_support_fraction`, `geometry_status`, `partial_context`), FastAPI path-confined endpoints, and Streamlit inspection UI.

### B. Executed Experiments & Measured Outcomes (`artifacts/cloudsen12_eval/`)
- **`B0_sen2cor_scl` (`external_b0_*.json`, `locked_test_*_b0.json`, `fig5_sen2cor_scl_audit.png`):** Misses most shadows (`0.1659` val / `0.1827` test IoU at `509×509`; `0.1079` val / `0.0056` test IoU at `2,000×2,000` where 4/6 scenes have `0` `SCL=3` pixels; `SCL∈{0,1}` properly mapped to `IGNORE`) while keeping clear water high (`91.70%–98.41%`). `external_unetmobv2_v2` (`0.639–0.717` test IoU) serves strictly as a non-independent upper reference.
- **`509×509` Supervised Pilot (`val_w05_25pct_3seeds.json`, `locked_test_509_w05.json`, `val_w05_fixedsub_25pct_3seeds.json`, `locked_test_509_w05_fixedsub.json`):**
  - Pure `B1_unet` retains only `0.47%` (`val`) / `7.69%` (`test`) of true clear water at `25%` labels (`w05`, 3 coupled seeds); `B3_hard_geometry` lifts true `clear_water_retention` to **`54.10%` (`val`, `+53.6` pts)** and **`34.12%` (`test`, `+26.4` pts)** while improving IoU (`0.3400` vs `0.2891` val; `0.2353` vs `0.2285` test).
  - Decoupling `sampling_seed = 42` from `model_seed ∈ {42, 43, 44}` cuts `B1` test IoU SD `5×` (`0.0276 → 0.0052`); `B3` achieves `p = 0.048` on `seed = 43` (`+39.3` pts CWR) while `seed = 44` matches `B1` identically (`0.0%` CWR), showing Stage-1 cloud-mask dependency.
- **`P1` Diagnostics (`p1_diagnostics.json`, `fig4_p1_isolation_and_diagnostics.png`):**
  - `B3` beats recall-matched `B1`, `+180°` wrong azimuth, and shuffled-cloud controls on all 3 seeds; deliberately cropping clouds (`509 → 128 px`) proves `0.0` exact fallback on `67.3%` `support == 0` pixels and `-3.07` pts `B3` recall on the `32.7%` low-positive-support zone; `B4_soft_residual` modifies `0.02–1.14%` of pixels (`mean |Δ| = 0.007–0.181`, zeroing `prior` changes IoU `<= 0.0012`).
- **`E06` Step-Size & `E09` CPU Profile (`e06_height_sensitivity.json`, `cpu_profile.json`, `fig3`, `fig6`):** Refining height steps (`500 m → 250 m → 100 m`) lifts `B3` val IoU monotonically (`0.3627 → 0.3665 → 0.3688`) while `B4` stays flat (`0.3079`). Streaming `B4` adds `+8.0%` CPU latency (`349.0` vs `323.1 ms/patch`, `11.87 MB` peak Python alloc).
- **Leak-Free `2,000×2,000` 3-Fold OOF Context Study (`context_study_2000_oof.json`, `locked_test_2000_context_oof.json`, `fig2`):** With `selection_split="val"`, `B4` reaches `0.7873` (`509 px` val, `71.92%` CWR) and `0.4434` (`509 px` test, `p = 0.684`), collapses at `2,000 px` test (`0.0114`), and never statistically outperforms `B5_support_only` or `B6` controls (`p >= 0.196`). All `6` test central `256×256` windows contain `0` reference clear-water pixels (`CWR = None`).
- **Fresh `25`-ROI Confirmatory Holdout (`fresh_holdout_25rois_eval.json`, `fig6_fresh_holdout_and_step_size.png`):** Across `125` unseen patches (`32.39M` px, `2.20M` ref clear-water px) with frozen `val` recall-matching biases, `B3` reaches **`0.2656` IoU** and **`48.68%` clear-water retention** vs `B1` (`0.2328`, `1.52%`), `B1_matched` (`0.2349`, `3.02%`), `B3_wrong_azimuth` (`0.2547`, `47.62%`), `B3_shuffled_cloud` (`0.2547`, `41.46%`), `B4` (`0.2348`, `1.55%`), and `B0_sen2cor_scl` (`0.1701`, `87.70%`).

---

## 3. What Needs Careful Oversight (Risks, Caveats & Limitations)

Do **not** overlook these critical boundaries when presenting, deploying, or extending this codebase:

1. **No Proven Learned Residual Advantage (`B4_soft_residual`):** Across `509×509` pilot (`val` & `test`), `2,000×2,000` leak-free OOF (`p >= 0.196`), and the `25`-ROI fresh holdout (`0.2348` vs `0.2328` IoU), `B4` does **not** statistically outperform `B1`, `B5_support_only`, or `B6` negative controls. Do **not** present `B4` as a working accuracy gain yet.
2. **Operational Trade-Offs of Hard Filtering (`B3_hard_geometry`):**
   - `B3` improves clear-water retention substantially (`+26.4` to `+53.6` pts pilot, `+45.7` pts fresh holdout), **at the cost of shadow recall** when clouds lie just off-crop (`-3.07` pts on `128 px` cropped clouds) or height discretization misses a cloud (`500 m` step = `86.6 px` jump at `60°` SZA; reduced via `100 m` steps).
   - `B3` is **gated by Stage-1 cloud quality**: when Stage-1 misses or over-predicts clouds (as observed on `fixedsub seed = 44`), `B3` yields `0.0%` water improvement over `B1`. Shadow precision on `25%` models also remains low (`27–32%`).
3. **`2,000×2,000` Test Sample Skew & Missing Central Water:** Only `6` test scenes (`393,216` central target pixels) exist in `cloudsen12_l2a_2000_manifest.parquet`, with **`0` reference clear-water pixels** in any central `256×256` window (`CWR = None`), and leave-one-scene-out shows `ROI_15476` drives most of `B4`'s `509 px` IoU (`0.443 → 0.124` when dropped).
4. **Unseeded Multi-Budget Curve (`10%, 50%, 100%`):** Only `25%` has `3` seeds (`42, 43, 44`); the `10%`, `50%`, and `100%` points rely on a single seed (`42`), so multi-budget label-efficiency curves still need multi-seed error bars.
5. **Legacy Pre-Provenance Files & Saved `summary.json` Training Logs:** All active evaluation JSONs (`val_w05_25pct_3seeds.json`, `locked_test_509_w05.json`, `context_study_2000_oof.json`, `locked_test_2000_context_oof.json`, `cpu_profile.json`, `budget_counts.json`, `clean_rebuild_report.json`, `e06_100m_confirm_15rois.json`, `e06_confirm_15rois_baseline.json`, plus `fixedsub`, `B0`, `P1`, and `25`-ROI holdout JSONs) now carry `provenance` (`6d9b5f7` or `982d01b`). Only three superseded archival files (`val_summary.json`, `context_study_2000.json`, `synthetic_context_check.json`) and previously trained `summary.json` logs inside `artifacts/cloudsen12_runs_w05*` predate `train.py`'s `6d9b5f7` provenance schema.
6. **External Reference, `100 m` Step Trade-Off & Physics Assumptions:** `external_unetmobv2_v2` overlaps CloudSEN12+ geography (never rank as an independent baseline). On the `15`-ROI out-of-sample check (`e06_100m_confirm_15rois.json`), `100 m` height spacing increased recall (`+0.79` pts over `500 m`) at a `-5.71` pt CWR cost (`0.2166` vs `0.2177` IoU), showing `500 m` remains safer for water preservation. Physics projection assumes flat terrain, near-nadir viewing (no parallax), `[0.5, 8.0] km` uniform bounds, and uncalibrated logits.

---

## 4. What Needs to Be Executed Again (Prioritized Re-Run Checklist)

### Priority A — Local CPU Re-Runs & Audits (**COMPLETE**)
- [x] **Refreshed Provenance Across All Active JSONs:** Re-ran `evaluate.py` (`val_w05_25pct_3seeds.json`, `locked_test_509_w05.json`), `context_experiment.py` (`context_study_2000_oof.json`, `locked_test_2000_context_oof.json`), `profile_cpu.py` (`cpu_profile.json`), and `generate_figures.py` (`budget_counts.json`) — all carry commit `6d9b5f7` `provenance`.
- [x] **Clean-Directory Cold Rebuild Verification (`scripts/verify_clean_rebuild.py`):** Copied `51` tracked files into a sterile temp directory (`0` cached data/artifacts), verified `requirements.lock` (`80` pinned packages), passed `30` pytest tests (`11.50s`), ran smoke audit & seed-separated training, and verified `0` cross-split/cross-fold overlap on all real manifests (`clean_rebuild_report.json`: `PASS`).
- [x] **Out-of-Sample `100 m` Height-Spacing Confirmation (`e06_100m_confirm_15rois.json`, `e06_confirm_15rois_baseline.json`):** Tested on `15` brand-new unseen ROIs (`75` patches, `19.43M` px, `608,979` ref clear water px, disjoint from all `101` prior ROIs): `B3` (`500 m`) achieves `0.2177` IoU / `71.42%` CWR vs `B1_matched` (`0.1919` / `0.14%`), while `100 m` raises recall (`0.4474 → 0.4553`) at lower CWR (`65.71%`, `0.2166` IoU).
- [ ] *(Optional Clean Training Replay)* Re-run `train.py` (`w05` & `w05_fixedsub`) if uniform `6d9b5f7` `summary.json` provenance inside saved checkpoint folders is desired (model behavior and weights are unchanged).

### Priority B — External GPU & Dataset-Scale Runs (Cannot Run Meaningfully on CPU Pilot Alone)
- [ ] **Scale `2,000×2,000` Training & Evaluation (`847` ROIs available in `cloudsen12-l2a`):** Expand beyond `12 train / 8 val / 6 test` scenes to `40–100+` ROIs on GPU, ensure `test` central windows include reference clear-water bodies, and re-run 3-seed OOF `256 / 509 / 2,000` comparisons (`B4` vs `B5_support_only` vs `B6_block_shuffled`) to settle whether directional `ShadowFusion` works at scale.
- [ ] **Pretrain & Un-Defer `E02` (`B2_ssl_unet`):** Pretrain a verified 6-band Sentinel-2 L2A self-supervised encoder (MoCo/DeepCluster) matching `EXPECTED_BANDS` and `radiometric_scale=10000.0`, verify via `verify_and_load_ssl_encoder`, and evaluate across `10–100%` budgets.
- [ ] **Multi-Seed Full Budget Curve (`10%, 25%, 50%, 100%` × `seeds 42, 43, 44`):** Run `seeds 43, 44` with fixed `--sampling-seed` across `10%`, `50%`, and `100%` (currently only `25%` has 3 seeds) to establish variance-separated learning curves.

---

## 5. Detailed Phase Checklist (Historical Record)

### Phase A — Foundation & Literature (Week 1) — **COMPLETE**
- [x] Problem scope, architecture decisions, and limitations documented in [README.md](README.md)
- [x] 15-source literature matrix & research questions (`RQ1`–`RQ3`) in [research/literature_matrix.md](research/literature_matrix.md)
- [x] Experiment protocol (`E01`–`E09`) & acceptance criteria frozen in [research/experiment_matrix.md](research/experiment_matrix.md)
- [x] Citation metadata added in [CITATION.cff](CITATION.cff)

### Phase B — Core Engineering & Invariants (Weeks 3, 5, 6, 9) — **COMPLETE**
- [x] Data loader, unpadding (`Window`), nodata mapping, Parquet/SQLite registry, WGS84 footprint audit, and `collect_run_provenance`
- [x] Physics projection engine (`prior_with_support`), `ShadowFusion` NaN-safe fallback, `verify_and_load_ssl_encoder`, `MaskedSegmentationLoss`
- [x] Exact 4×4 `ConfusionAccumulator`, paired ROI-cluster bootstrap, shared `inference.py`, FastAPI `api/app.py`, Streamlit `dashboard/app.py`
- [x] All `30` unit/E2E tests in `tests/` + `6` audit unit tests in `docs/shadowsense_water_audit.py` pass

### Phase C — Real Data Ingestion (CloudSEN12+) — **COMPLETE**
- [x] `509×509` pilot (`250` patches / `50` ROIs, `manifests/cloudsen12_l2a_manifest.parquet`)
- [x] `2,000×2,000` context subset (`26` scenes, `manifests/cloudsen12_l2a_2000_manifest.parquet`)
- [x] `509×509` fresh regional holdout (`125` patches / `25` unseen test ROIs, `manifests/cloudsen12_l2a_fresh_holdout_manifest.parquet`)

### Phase D & Audit (`P0`–`P2`, `E01`–`E09`) — **COMPLETE ON CPU (Follow-ups in §4)**
- [x] Completed `E01`, `E03`, `E04`, `E05`, `E06` (`100 m` B3 sweep), `E07`, `E08`/`2k` OOF (`selection_split="val"`), `E09`, `B0` SCL audit, `P1` isolation + cropped-cloud fallback, `sampling_seed` separation, and `25`-ROI fresh holdout (`E02` formally deferred under §7.3 Checkpoint Gate).

### Phase E — Publication, Demo & Docs — **COMPLETE**
- [x] Generated `fig1..fig6.png`, `budget_counts.json`, `demo_b1_vs_b3_509.png`, `requirements.lock`, `RESEARCH_AND_EVALUATION_DOSSIER.md`, `HOW_IT_WORKS.md`, `research/pdf_compliance_verification.md`, and `research/manuscript_draft.md`.

---

## 6. How Big Is the Sentinel-2 Dataset & Which APIs Can We Use?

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
