# Verification Reports: Engineering Review & Build Audit (`docs/`)

**Audited against:**
1. `docs/ShadowSense_AI_Engineering_Review.pdf` (Pages 1–10, dated 20 Dec 2026)
2. `docs/ShadowSense_AI_Build_Audit.pdf` (Pages 1–6, dated 26 Dec 2026) & `docs/shadowsense_water_audit.py`

**Verified on:** 2026-12-26 against current repository source, configs, experiments, artifacts, `docs/shadowsense_water_audit.py` (`6` tests OK), and `pytest -v` (`30 passed`, `0 failed`).

---

## Executive Verdict

- **Core Architecture, Physics, Data Integrity, Security & Controlled Protocols:** **Implemented and verified** in code and automated tests.
- **Additional Hardening Applied During This Audit:**
  1. Upgraded `scripts/train.py` (`_atomic_torch_save`, `_atomic_write_text`, `config_hash` + `checkpoint_sha256` + `baseline_checkpoint_sha256` in `summary.json`) and `scripts/run_phase_d.py` so multi-seed recovery resumes **only** when manifest, config, checkpoint, and baseline hashes all match (Review p.4 *Run recovery*).
  2. Upgraded `scripts/audit.py` with cross-split bounding-box footprint intersection checks within matching CRS plus per-split & nested-budget (`10%, 25%, 50%, 100%`) pixel, shadow, and water counts (`artifacts/cloudsen12_eval/budget_counts.json`, Review p.3 *Spatial isolation* & p.5 *Label budgets*).
  3. Added entry-point shared-inference parity checks in `tests/test_e2e_api.py` verifying identical masks and geometry flags between `run_patch_inference` (CLI/Streamlit) and FastAPI `/predict` + `/artifacts/{id}` (Review p.2 *Shared inference*).
  4. Added `scripts/generate_figures.py` (`artifacts/figures/fig1..fig3.png`), `scripts/demo.py`, and `research/manuscript_draft.md` for Week 9–10 deliverables (Review p.10).
- **Legitimately Deferred / Scope-Bounded Items (by Gate Decision or CPU Budget):**
  - `E02` (`B2_ssl_unet`): **Formally deferred under §7.3 Checkpoint Gate** in `research/experiment_matrix.md` (no verified 6-band Sentinel-2 L2A MoCo/DeepCluster weights; RGB/ImageNet rejected).
  - Multi-seed `10%/50%/100%` (`s43, s44`) and scaling `2,000×2,000` scenes to 40+ ROIs: `25%` 3-seed (`42, 43, 44`) + `10%/50%/100%` (`s42`) + 3-fold OOF `2,000×2,000` (`val` & `test`) are complete on CPU; larger GPU scaling remains an external compute follow-up.

---

## Page-by-Page Compliance Matrix

### Page 1–2: Problem, Scope & Software Architecture

| PDF Requirement (Review p.2) | Implementation Evidence | Status |
| :--- | :--- | :--- |
| **Operational / Downstream Value**: Measure clear-water retention & missed shadows separately; avoid water-mapping claims until tested | `compute_metrics_from_confusion` (`src/shadowsense/evaluation/metrics.py`) reports `clear_water_retention`, `water_fp_rate`, `shadow_recall`; `README.md` & `manuscript_draft.md` state masking scope explicitly. | **PASS** |
| **Task Definition**: Four classes + separate `ignore=255` + original extent | `loader.py` (`CLEAR=0, THICK_CLOUD=1, THIN_CLOUD=2, SHADOW=3, IGNORE=255`); smoke fixture + `scripts/demo.py`. | **PASS** |
| **Research Focus**: Name `B5` as main comparator; keep `B1` for practical benefit | `research/experiment_matrix.md`, `configs/zero_prior.yaml`, `configs/support_only.yaml`, `scripts/context_experiment.py`, `README.md`. | **PASS** |
| **Scope Discipline**: Supervised comparison before SSL / UI / API | Controlled `B1`–`B6` comparisons completed prior to `E02` deferral; UI/API built on shared service. | **PASS** |
| **Separation of Concerns**: Pure projection independent of training/UI/storage; fixed boundary units | `src/shadowsense/geometry/projection.py` takes NumPy arrays + `(pixel_m, heights_m, az_deg, zen_deg)` with zero torch/UI imports. | **PASS** |
| **Shared Inference**: One service for CLI, API, Streamlit; parity verified | `src/shadowsense/inference.py` used by `scripts/export.py`, `scripts/demo.py`, `api/app.py`, `dashboard/app.py`; tested in `tests/test_e2e_api.py`. | **PASS** |
| **Interface Contracts (§6)**: Return original shape, transform, model hash, input product, context coverage | `api/app.py` `/predict` (`InferenceResult`) returns `original_shape`, `transform`, `checkpoint_sha256`, `input_product`, `context_coverage`, `zero_support_fraction`, `crs`. | **PASS** |
| **Modularity of Fusion (§7.2)**: Freeze backbone weights AND BatchNorm stats; cache baseline logits for controls | `scripts/train.py` freezes backbone params, calls `model.backbone.eval()`, caches validation baseline logits (`_cache_val_baseline_logits`), and `context_experiment.py` shares exact frozen OOF logits across all controls. | **PASS** |
| **Inspection Interface (§8)**: Score, valid pixels, projection support, missing source areas, legend side-by-side | `dashboard/app.py` displays RGB, predicted mask with legend, geometry prior, spatial support map (`Mean`, `Zero` %), shadow score, error map, metrics, and GeoTIFF downloads. | **PASS** |

---

### Page 3 & Page 6–7: Data, Provenance, Metadata & Physics

| PDF Requirement (Review p.3, p.6, p.7) | Implementation Evidence | Status |
| :--- | :--- | :--- |
| **Dataset Choice & Provenance**: Pin CloudSEN12+ release, product, `real_proj_shape`, independent shadow & water counts | `scripts/ingest_cloudsen12.py` pins `tacofoundation:cloudsen12-l2a` (`509` & `2000`) + `cloudsen12-extra` `lc10`; counts persisted in `artifacts/cloudsen12_eval/budget_counts.json`. | **PASS** |
| **Spatial Isolation**: Audit `roi_id`, `acquisition_id`, `sha256` duplicates & footprint intersections across splits | `registry.py` (`verify_split_integrity`) checks `roi_id`, `acquisition_id`, and `sha256`; `scripts/audit.py` checks both exact `(crs,transform,shape)` collisions and cross-split bounding-box intersections (tested in `tests/test_phase_d_setup.py`). | **PASS** |
| **Band Alignment**: Verify indices (`B02,B03,B04,B08,B11,B12`); continuous resampling for reflectance vs nearest neighbor for masks | `cloudsen12.py` maps L2A `(1,2,3,7,10,11)` & L1C `(1,2,3,7,11,12)`; `loader.py` uses bilinear/nearest resampling appropriately. | **PASS** |
| **Version & Padding**: Read `real_proj_shape`, strip artificial zero padding | `extract_cloudsen12_patch_arrays` crops `[:crop_h, :crop_w]` using `real_shape` (`509` or `2000`, matching TACO bottom/right zero-padding spec; note Review p.3 text guessed left/bottom from blueprint before seeing TACO files, whereas real TACO release card documents bottom/right `509→512` / `2000→2048`). | **PASS** |
| **Metadata Conversion**: Map `s2_mean_solar_azimuth_angle` & `s2_mean_solar_zenith_angle`, validate angles `[0,360)` and `[0,80)`, report missing rate | `ingest_cloudsen12.py` & `geometry/projection.py` (`validate_geometry`); `audit.py` reports `missing_or_invalid_angles` & `valid_angle_rate` (`1.0` on real subsets). | **PASS** |
| **Projection Physics & No-Wrap**: Map-coordinate alignment, non-square grids, rotated transforms, 357-shift exactness | `tests/test_geometry.py` passes 357 shifts, rotated affine transform, cardinal directions, zero zenith, and non-square/invalid spacing checks. | **PASS** |
| **Projection Uncertainty & Spatial Support**: Positive/finite heights validator, `max`/`mean`/`weighted` aggregation, per-pixel `support` map, `E06` sweeps | `prior_with_support` validates positive finite nonempty heights; `scripts/eval_height_sensitivity.py` tested 7 `E06` sweeps (`artifacts/cloudsen12_eval/e06_height_sensitivity.json`). | **PASS** |
| **Streaming Bounded Memory (Review p.7)**: Incremental accumulator vs stacked `O(N*H*W)` numerical equality (`max_abs_diff = 0.0`) | `prior_with_support` uses in-place accumulators (`91.55 MiB` vs `503.54 MiB` at `2,000×2,000`, `max_abs_diff = 0.0`), verified in `tests/test_geometry.py` & `context_study_2000_oof.json`. | **PASS** |
| **Exact NaN-Safe Fallback (§7.2, Review p.6–7)**: Return exact baseline logits when `available==0` or `support==0`, even with NaN/Inf in inactive branches | `ShadowFusion.forward` uses `torch.nan_to_num` + `torch.where(active_mask, ...)`; mixed-batch NaN safety verified in `tests/test_models_metrics.py`. | **PASS** |

---

### Page 4: Integrity, Security & Engineering Delivery

| PDF Requirement (Review p.4) | Implementation Evidence | Status |
| :--- | :--- | :--- |
| **Path Restrictions (§6)**: Confine reads under `artifacts_dir` / `models_dir`; reject traversal | `resolve_registered_artifact` & `resolve_checkpoint` verify `.is_relative_to(...)`; traversal tested in `tests/test_e2e_api.py`. | **PASS** |
| **Checkpoint Integrity (§5)**: Verify payload dict, variant, hashes before loading | `load_model_from_checkpoint` checks dict schema & `MODEL_VARIANTS`; `ssl.py` enforces `verify_and_load_ssl_encoder`; untrusted test in `tests/test_e2e_api.py`. | **PASS** |
| **Registry Integrity (§5.1)**: Reject duplicate inputs across partitions; link completed runs to config, model, manifest digests, artifacts | `ExperimentRegistry` (`roi`, `patch`, `run` SQLite FK + `length(hash)=64` checks + `manifest_hash` + `artifact_uri`). | **PASS** |
| **Resource Bounds & E09 Profiling**: Bound max raster dimensions; profile CPU latency & memory | `inference.py` enforces `MAX_RASTER_DIM = 4096`; `scripts/profile_cpu.py` outputs `artifacts/cloudsen12_eval/cpu_profile.json` (`B1 323.1 ms`, `B4 349.0 ms`, `11.87 MB` peak alloc). | **PASS** |
| **Release Governance (§11)**: Code/data/checkpoint terms listed separately; redistribution-safe fixture & SHA-256 tracking | `README.md` Release Governance section + `CITATION.cff` + `smoke_manifest.parquet` / `audit.py --generate-smoke` checksum tracking. | **PASS** |
| **Geospatial Export Roundtrip**: Shape, CRS, transform, pixel values, nodata roundtrip | `tests/test_data_registry.py` (`test_raster_roundtrip_preserves_crs_transform_shape`) + `scripts/export.py`. | **PASS** |
| **Reproducibility & Atomic Hash-Checked Recovery**: Separate smoke & real workflows; atomic writes & resume only on matching hashes | `README.md` splits smoke vs CloudSEN12+ workflows; `train.py` writes checkpoints/summaries atomically and `run_phase_d.py` verifies manifest, config, checkpoint, and baseline SHA-256 before skipping (tested in `tests/test_phase_d_setup.py`). | **PASS** |

---

### Page 5 & Page 8–10: Experimental Design, Literature & Week 9–10 Deliverables

| PDF Requirement (Review p.5, p.8, p.9, p.10) | Implementation Evidence | Status |
| :--- | :--- | :--- |
| **Matched Controls & Negative Controls**: `B5_zero_prior`, `B5_support_only`, `B6_wrong_azimuth` (180°), `B6_shuffled_cloud` | All implemented in `fusion.py`, configured in `configs/*.yaml`, run on `509×509` & `2,000×2,000` OOF (`val` and locked `test`). | **PASS** |
| **Label Budgets & Pixel Counts**: `10%, 25%, 50%, 100%` nested ROIs; exact pixel/shadow/water counts per budget & split | `nested_train_groups` strict nesting tested in `tests/test_data_registry.py`; `budget_counts.json` records exact counts; `36` `w05` runs evaluated on `val` & `test` (`s42, s43, s44` at `25%`; `s42` across full `10–100%` curve; multi-seed `10/50/100%` on CPU deferred). | **PASS** (`25%` 3-seed + `10–100%` `s42`) |
| **Statistical Analysis**: Paired ROI-cluster bootstrap recomputing pooled IoU with 95% CI, keeping ROI dates/crops together | `src/shadowsense/evaluation/bootstrap.py` (`paired_roi_bootstrap`), tested in `tests/test_models_metrics.py`, reported across `val` & locked `test` JSONs. | **PASS** |
| **Literature Matrix (15 Sources) & Replication Declaration**: Cite Gbodjo et al. (2026) properly, cover all 15 sources, separate L1C vs L2A metrics | `research/literature_matrix.md` includes all 15 sources + explicit L1C vs L2A replication boundary. | **PASS** |
| **Context Separation Protocol (Review p.9)**: Hold target & baseline logits fixed while varying source (`256/509/2,000`), OOF Stage-1 logits, plus independent full-crop deployment check (`509` runs) | `scripts/context_experiment.py` (3-fold OOF fixed-target `256/509/2000` `val` & `test`) + independent `509×509` full-crop suite (`artifacts/cloudsen12_runs_w05/`). | **PASS** |
| **Week 9–10 Deliverables (Review p.10)**: Figures from stored counts, negative results documented, small demo, manuscript draft | `scripts/generate_figures.py` (`artifacts/figures/fig1..4.png`), `scripts/demo.py` (`demo_b1_vs_b3_509.png`), `README.md` negative-control section, and `research/manuscript_draft.md`. | **PASS** |

---

## Part II: Build Audit Compliance (`docs/ShadowSense_AI_Build_Audit.pdf`, 26 Dec 2026)

| Audit Priority & Item | Verification / Code & Experiment Evidence | Status |
| :--- | :--- | :--- |
| **Snapshot Archive before Fixes** | Original v1 JSON/CSV outputs preserved untouched in `artifacts/pilot_v1_archive/`. | **PASS** |
| **P0 — Raw TACO Padding Edge & `src.transform` Alignment** | Inspected raw `cloudsen12-l2a` & `cloudsen12-extra` GeoTIFFs: `512→509` (`3,063` right/bottom zero px) and `2,048→2,000` (`194,304` right/bottom zero px), identical `src.transform` across imagery, `lc10`, and `cloudmask_sen2cor`. `scripts/ingest_cloudsen12.py` uses `Window(0, 0, crop_w, crop_h)` + `src.window_transform`; top-left slicing leaves `0` zero-padding pixels. | **PASS** |
| **P0 — Cross-UTM WGS84 Bounds Audit** | `scripts/audit.py` transforms all patch bounds to `EPSG:4326` via `rasterio.warp.transform_bounds` before cross-split intersection checks (zero overlaps across both real manifests + cross-UTM test in `tests/test_phase_d_setup.py`). | **PASS** |
| **P0 — Exact 4×4 Water Confusion & Water Mask Indexing Fix** | `src/shadowsense/evaluation/metrics.py` implements `compute_water_report` & `water_confusion_4x4` matching `docs/shadowsense_water_audit.py` (`clear_water_retention = m[CLEAR,CLEAR]/m[CLEAR].sum()`, `None` when `0` clear water, `clear_water_lost_to_shadow`, `clear_water_lost_to_cloud`, `invalid_predictions`, `global_confusion_4x4`, `per_roi`). Fixed `w_arr[0] == 1` in `scripts/evaluate.py`; 5 audit unit cases in `tests/test_models_metrics.py` + `docs/shadowsense_water_audit.py` pass. | **PASS** |
| **P0 — External `B0` Sen2Cor `SCL=0,1 → IGNORE` Audit** | `scripts/eval_external_baselines.py` maps raw SCL `0,1→255` (`IGNORE`), logs `raw_scl_histograms`, `per_scene`, and `confusion_matrices`. `509` `test` (`0` invalid, `98.41%` CWR); `2,000` `test` (`0` invalid, `96.71%` CWR, `4/6` scenes `0` `SCL=3` px); visual histograms, per-scene breakdown & `ROI_12416` aligned overlay rendered in `artifacts/figures/fig5_sen2cor_scl_audit.png`; `external_unetmobv2_v2` flagged as non-independent upper reference only. | **PASS** |
| **P0 — Leak-Free 2k OOF Model Selection & Missing-Water Disclosure** | `scripts/context_experiment.py` selects `best_state` strictly on `val` (`selection_split="val"`), records `oof_folds_rois`, and logs central target `eval_scene_central_counts` (`0` reference clear water across all 6 `test` windows, so `clear_water_retention = None`). | **PASS** |
| **P1 — Exact Fallback, Cropped Source Clouds & `B3` Isolation** | `scripts/run_audit_p1.py` (`artifacts/cloudsen12_eval/p1_diagnostics.json`): exact `0.0` diff on missing angles & `support==0`; identical `sup==0` recall (`0.6815 / 0.6214 / 0.7069`); `128px` cropped-source-cloud test shows `B3` recall `-3.07` pts vs `B1` (`2.44%` mean support); `B3` outperforms recall-matched `B1`, `+180°`, and shuffled controls across all 3 seeds on `val` (`54.10%` vs `0.48%` CWR) and `test` (`34.12%` vs `7.69%` CWR). | **PASS** |
| **P1 — `B4_soft_residual` Collapse & Prior Resolution Diagnosis** | Diagnosed in `p1_diagnostics.json` (`mean_abs_delta = 0.0070–0.1812`, zeroing `prior` changes IoU `<= 0.0012`, `prior > 0.1` alone gets `0.083–0.099` GT IoU across coarse `500 m` height steps). | **PASS** |
| **P2 — Seed Separation, Provenance, Clean Rebuild, `fig1..6` & Fresh Holdout** | Separated `--sampling-seed` (`train.py`, `run_phase_d.py`) and executed `sampling_seed=42` fixed 3-seed sweep (`B1` test SD `0.0276 → 0.0052`), refreshed all active evaluation/OOF/CPU-profile/budget JSONs with `collect_run_provenance` (`6d9b5f7`), ran `25`-ROI fresh holdout (`48.68%` CWR vs `3.02%` `B1_matched`, `0.2656` vs `0.2349` IoU) and `15`-ROI `100 m` out-of-sample `E06` check (`e06_100m_confirm_15rois.json`), generated `fig1..fig6.png`, and verified sterile clean-directory cold rebuild via `scripts/verify_clean_rebuild.py` (`clean_rebuild_report.json`: `51` files isolated, `30 passed`, `0` fold/split overlaps). | **PASS** |
