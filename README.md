# ShadowSense AI

Physics-guided, label-efficient cloud shadow segmentation for Sentinel-2 imagery.

> **New to the project?** Read [HOW_IT_WORKS.md](HOW_IT_WORKS.md) for a plain-English, end-to-end walkthrough of how Sentinel-2 data, sunlight geometry, AI models, and controls work together.  
> **Research & Audit Docs:** [Expert Project Audit](PROJECT_AUDIT.md) | [Project Status & Re-Run Plan](plan.md) | [Technical & Evaluation Dossier](RESEARCH_AND_EVALUATION_DOSSIER.md) | [Engineering & Build Audit Verification](research/pdf_compliance_verification.md) | [Manuscript Draft](research/manuscript_draft.md) | [Demo Script](scripts/demo.py) | [Figure Generator](scripts/generate_figures.py) | [Pinned Lockfile](requirements.lock)

## Problem and Scope

Cloud shadows and naturally dark surfaces (such as water bodies, dark soil, and topographic shadows) look spectrally similar in optical Sentinel-2 imagery. A mistaken mask discards valid land/water observations or leaves shadow contamination in downstream analyses.

ShadowSense combines a learned 4-class cloud/shadow segmentation network (`clear=0`, `thick_cloud=1`, `thin_cloud=2`, `shadow=3`, `ignore=255`) with a **support-aware soft geometric prior** derived from solar zenith/azimuth projection over plausible cloud heights, fused via a zero-initialized residual module (`ShadowFusion`).

**Scope note:** Cloud shadow detection is *not* cloud removal; outputs identify obscured observations rather than reconstructing surface reflectance underneath.

## Architectural Decisions

| Decision | Rationale |
| :--- | :--- |
| **Support-aware soft residual vs. hard masking** | Cloud heights are unknown and source clouds may lie outside a 509 px patch. `ShadowFusion` receives both the projected cloud envelope (`prior`) and per-pixel in-bounds source coverage (`support` in `[0, 1]`), returning exact baseline spectral logits wherever `support == 0` while preserving recall when geometry is partial. |
| **Bounded-memory streaming projection** | `prior_with_support` updates running maximum and support accumulators in place (`O(H*W)` memory instead of stacking `N_heights * H * W`), enabling 2,000×2,000 context experiments on CPU. |
| **ROI-level & content-hash partitions** | Patches within the same ROI or acquisition share spatial/atmospheric context. Splits (`train`/`val`/`test`) strictly isolate `roi_id`, `acquisition_id`, spatial footprints, and `sha256` file content. |
| **Spectral fallback on missing metadata or zero support** | When solar zenith/azimuth are missing, invalid, NaN, or `support == 0`, `ShadowFusion` uses NaN-safe `torch.where` gating to return exact baseline spectral logits rather than fabricating geometry. |
| **No-wrap translation** | Candidate cloud projections use zero-padded boundary shifts instead of `np.roll` so clouds near one edge never wrap around to create false shadows on the opposite border. |

## Repository Layout

```text
src/shadowsense/
  data/         # GeoTIFF loader, band alignment, CloudSEN12 label mapping, Parquet + SQLite registry
  geometry/     # No-wrap solar displacement, CRS-aware grid direction, height-sweep candidate prior
  models/       # U-Net baseline, ShadowFusion residual module, SSL encoder hooks, masked losses
  evaluation/   # Aggregated IoU/Dice/Precision/Recall, water FP rate, paired ROI-cluster bootstrap
  inference.py  # Shared inference service used by CLI, FastAPI, and Streamlit
configs/        # YAML configs for baseline (B1), hybrid (B4), and SSL (B2) experiments
scripts/        # audit.py, train.py, evaluate.py, export.py
api/            # Local FastAPI inference & artifact service (§6 contract)
dashboard/      # Local Streamlit inspection app (§8 UI states & layout)
tests/          # Unit invariants (§9) and end-to-end smoke tests
research/       # Literature matrix, novelty gate, and E01-E09 experiment protocol
manifests/      # Dataset manifests and split metadata
artifacts/      # Saved checkpoints, GeoTIFF masks, run metadata
```

## Dataset Provenance & Setup

Designed primarily for **CloudSEN12** high-quality dense labels (`B2, B3, B4, B8, B11, B12` aligned to 10 m grid, with `sun_azimuth`, `sun_zenith`, `crs`, `transform`, and `roi_id` metadata).
- CloudSEN12 paper: Aybar et al. (2022), *Scientific Data* (`doi:10.1038/s41597-022-01878-2`)
- Dataset release: `https://zenodo.org/records/7320147`
- Metadata documentation: `https://huggingface.co/datasets/tacofoundation/cloudsen12`

## Quickstart

### 1. Environment setup

```powershell
uv venv --python 3.11 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
```

### 2. One-command smoke test

Run the unit test suite (including all §9 physics, no-wrap, label, nodata, split, raster roundtrip, and determinism checks) and synthetic end-to-end pipeline smoke test:

```powershell
pytest -v
```

### 3. Smoke Workflow (Offline Fixture)

```powershell
# Generate synthetic smoke dataset & manifest
python scripts/audit.py --generate-smoke --output-dir data_cache/smoke --manifest manifests/smoke_manifest.parquet --db artifacts/registry.db

# Train smoke baseline (B1) and hybrid (B4), then evaluate & export
python scripts/train.py --config configs/baseline.yaml --manifest manifests/smoke_manifest.parquet --seed 42 --fraction 1.0
python scripts/train.py --config configs/hybrid.yaml --manifest manifests/smoke_manifest.parquet --seed 42 --fraction 1.0
python scripts/evaluate.py --manifest manifests/smoke_manifest.parquet --split test --checkpoints artifacts/runs/
python scripts/export.py --manifest manifests/smoke_manifest.parquet --patch-id roi_te_01_p00 --checkpoint artifacts/runs/hybrid_soft_residual_b4_f100_s42/best.pt
```

### 4. Real CloudSEN12+ Workflow (509×509 & 2,000×2,000 Context)

```powershell
# 1. Stream a curated CloudSEN12+ L2A subset + ESA WorldCover water masks (requires .[ingest])
python scripts/ingest_cloudsen12.py --product l2a --max-train-rois 30 --max-val-rois 10 --max-test-rois 10 --workers 8 --seed 42

# 2. Run matched 25%-label baseline + geometry controls (B1, B3, B4, B5, B5_support, B6)
python scripts/run_phase_d.py --manifest manifests/cloudsen12_l2a_manifest.parquet --output-dir artifacts/cloudsen12_runs --db artifacts/cloudsen12_registry.db --seeds 42 --fractions 0.25 --variants B1 B3 B4 B5 B5_support B6

# 3. Evaluate on validation with ROI-cluster bootstrap & clear-water retention
python scripts/evaluate.py --manifest manifests/cloudsen12_l2a_manifest.parquet --split val --checkpoints artifacts/cloudsen12_runs/ --output artifacts/cloudsen12_eval/val_summary.json

# 4. Profile CPU latency & memory (E09) and export GeoTIFF predictions
python scripts/profile_cpu.py --manifest manifests/cloudsen12_l2a_manifest.parquet --split val --checkpoints artifacts/cloudsen12_runs/baseline_unet_b1_f25_s42/best.pt artifacts/cloudsen12_runs/hybrid_soft_residual_b4_f25_s42/best.pt
python scripts/export.py --manifest manifests/cloudsen12_l2a_manifest.parquet --patch-id ROI_00483__20190402T074611_20190402T074612_T39VWH --checkpoint artifacts/cloudsen12_runs/hybrid_soft_residual_b4_f25_s42/best.pt

# 5. Launch Streamlit inspection UI or FastAPI service
streamlit run dashboard/app.py
uvicorn api.app:app --reload
```

## Measured Results (CloudSEN12+ L2A Subset, Post-Audit)

All CloudSEN12+ experiments keep `roi_id`, `acquisition_id`, file `sha256`, and `EPSG:4326` WGS84 bounding-box footprints strictly disjoint across splits (`manifests/cloudsen12_l2a_manifest.parquet`: 30 train / 10 val / 10 test ROIs at `509×509`; `manifests/cloudsen12_l2a_2000_manifest.parquet`: 12 train / 8 val / 6 test scenes at `2,000×2,000`). Clear-water retention uses the exact 4×4 water-confusion definition (`m[CLEAR, CLEAR] / m[CLEAR].sum()`, or `None` when reference clear water is zero).

### 1. External Baselines (`B0`) & Labelled `509×509` Runs (`w05`: weighted CE + Dice `0.5`)

- **Operational Sentinel-2 Sen2Cor (`B0_sen2cor_scl`, `SCL∈{0,1}` → `IGNORE`)**:
  - `509×509` (`val` / locked `test`, `n=10` ROIs each): `shadow_iou = 0.1659` (`[0.0832, 0.2396]`) / `0.1827` (`[0.0932, 0.2770]`), `shadow_recall = 0.1679` / `0.1934`, `clear_water_retention = 91.70%` / `98.41%` (`invalid_predictions = 0`) ([external_b0_509_val.json](artifacts/cloudsen12_eval/external_b0_509_val.json), [locked_test_509_b0.json](artifacts/cloudsen12_eval/locked_test_509_b0.json)).
  - `2,000×2,000` (`val` `n=8` / locked `test` `n=6` scenes): `shadow_iou = 0.1079` (`[0.0006, 0.3150]`) / `0.0056` (`[0.0, 0.0249]`), `shadow_recall = 0.1182` / `0.0057`, `clear_water_retention = 92.58%` (`2,574,094` `SCL∈{0,1}` ignore px) / `96.71%` (`0` invalid; 4 of 6 test scenes predict zero `SCL=3` px) ([external_b0_2000_val.json](artifacts/cloudsen12_eval/external_b0_2000_val.json), [locked_test_2000_b0.json](artifacts/cloudsen12_eval/locked_test_2000_b0.json)).
- **CloudSEN12+ Reference (`external_unetmobv2_v2`)** *(shares CloudSEN12+ training geography; reference only, not ranked as an independent baseline)*:
  - `509×509` `val` / `test`: `shadow_iou = 0.6732` / `0.6390`, `clear_water_retention = 99.08%` / `94.72%`.
  - `2,000×2,000` `val` / `test`: `shadow_iou = 0.6599` / `0.7171`, `clear_water_retention = 98.37%` / `98.31%`.
- **Supervised `509×509` 25%-Label 3-Seed Evaluation (`seeds 42, 43, 44`, [val_w05_25pct_3seeds.json](artifacts/cloudsen12_eval/val_w05_25pct_3seeds.json), [locked_test_509_w05.json](artifacts/cloudsen12_eval/locked_test_509_w05.json), [p1_diagnostics.json](artifacts/cloudsen12_eval/p1_diagnostics.json))**:
  - `B1_unet` (`25%`): `val shadow_iou = 0.2681–0.3079` (mean `0.2891`, mean CWR `0.47%`); `test shadow_iou = 0.1995–0.2545` (mean `0.2285`, mean CWR `7.69%`).
  - `B3_hard_geometry` (support-gated hard prior, `25%`, no additional trainable parameters): `val shadow_iou = 0.3114–0.3627` (mean `0.3400`, mean CWR **`54.09%`**, `+53.6` pts vs `B1`); `test shadow_iou = 0.2022–0.2681` (mean `0.2353`, mean CWR **`34.12%`**, `+26.3` pts vs `B1`). Outperforms validation-matched `B1`, `B3_wrong_azimuth` (`+180°`), and `B3_shuffled_cloud` on all 3 seeds on `val` and on `s42–s43` of `test` (`s44` `test`: `0.2022` vs validation-matched `B1` `0.2028`), while cropped-cloud (`128px`: `-3.07` pts recall) & seed-separated sweeps (`sampling_seed=42` fixed: `B1` test SD `0.0052` vs `0.0276` coupled; `B3` seed 43 `0.2909` IoU, `62.48%` CWR; `s44` `fixedsub` early-stopping epoch-2 degeneracy diagnosed in [PROJECT_AUDIT.md](PROJECT_AUDIT.md)) isolate both true spatial precision and checkpoint cloud-quality dependence. On a **fresh `25`-ROI confirmatory holdout** (`125` unseen patches, `32.39M` px, frozen `val` thresholds; [fresh_holdout_25rois_eval.json](artifacts/cloudsen12_eval/fresh_holdout_25rois_eval.json)), `B3` reaches **`0.2656` IoU / `48.68%` CWR** vs `B1_val_matched` (`0.2349` / `3.02%`) and `B3_shuffled_cloud` (`0.2547` / `41.46%`); on the `15`-ROI confirmation holdout (`75` patches), `100 m` height stepping did not replicate (`0.2177 -> 0.2166` IoU, `71.42% -> 65.71%` CWR), and a **zero-geometry `B3_scene_cloudiness` rule** (`mean_cloud_prob < 0.1`) matches or beats `B3` on `509 val` (`s42/s44`) and `15-ROI confirm` (`s42/s44`) ([progress_review_diagnostics.json](artifacts/cloudsen12_eval/progress_review_diagnostics.json)).
  - `B4_soft_residual`, `B5_support_only`, `B5_zero_prior`, and `B6_wrong_azimuth` stayed close to `B1_unet` (`0.2710–0.3079` val, `0.1996–0.2548` test) because Stage-1 overfit the 30-ROI training split (`mean_abs_delta_logit = 0.0070–0.1812`, `0.02–1.14%` pixel flips) and uniform `500 m` height sweeps yield coarse `prior > 0.1` overlap (`0.083–0.099` GT IoU).
- **`E02` (`B2_ssl_unet`)**: Formally deferred under §7.3 Checkpoint Gate in [experiment_matrix.md](research/experiment_matrix.md) (no verified 6-band L2A MoCo/DeepCluster checkpoint; RGB/ImageNet weights rejected).
- **`E09` CPU Efficiency (`509×509`, [cpu_profile.json](artifacts/cloudsen12_eval/cpu_profile.json), [progress_review_diagnostics.json](artifacts/cloudsen12_eval/progress_review_diagnostics.json))**: `B1_unet` averages `319.85 ms/patch` (`1,927,972` params), `B3_hard_geometry` averages `334.30 ms/patch` (`+4.5%`, `0` additional trainable params), and `B4_soft_residual` averages `397.57 ms/patch` (`+24.3%`, `1,929,157` params, `11.87 MB` peak Python alloc).

### 2. `2,000×2,000` Context Window & Leak-Free 3-Fold OOF Study ([context_study_2000_oof.json](artifacts/cloudsen12_eval/context_study_2000_oof.json), [locked_test_2000_context_oof.json](artifacts/cloudsen12_eval/locked_test_2000_context_oof.json))

- **Geometry Coverage**: Increasing context from `509×509` to `2,000×2,000` increases cloud-source `support` on synthetic tilted geometry (`45°` SZA: `28.61% → 100.0%`, `60°` SZA: `15.21% → 68.99%`) while streaming cuts peak memory from `503.54 MiB` to `91.55 MiB` (`max_abs_diff = 0.0`).
- **Validation OOF (`n=8` scenes, `60` train targets, `selection_split="val"`, `19,750` ref clear-water px)**: `B1 = 0.6788` (`64.65%` CWR), `B5_zero_prior = 0.7472` (`71.35%`), and `B4_soft_residual` rises from `0.7276` (`256px`) to `0.7873` (`509px`, `71.92%` CWR) and `0.7831` (`2,000px`, `71.70%` CWR); however, `B5_support_only` (`0.7945` / `0.7804`), `B6_wrong_azimuth` (`0.7890`), and `B6_block_shuffled` (`0.7847` / `0.7798`) match `B4` within bootstrap uncertainty (`p >= 0.736`).
- **Locked Test OOF (`n=6` scenes, `selection_split="val"`, `0` ref clear-water px across all 6 central `256×256` windows -> `CWR = None`)**: `B1_unet = 0.3341`, `B5_zero_prior = 0.0252`, `B4_soft_residual = 0.3919` (`256px`) / `0.4434` (`509px`) / `0.0114` (`2,000px`), while `B5_support_only` (`0.3552 / 0.3757 / 0.0816`), `B6_shuffled_cloud` (`0.3844 / 0.3871 / 0.3626`), and `B6_block_shuffled` (`0.3873 / 0.3784 / 0.2984`) still overlap or beat `B4` (`p >= 0.196` across all context sizes), and leave-one-scene-out shows high sensitivity to `ROI_15476`. **Failure / Negative-Control Finding:** With `12` train / `6` test large scenes, learned soft fusion (`B4`) does not statistically outperform `B5_support_only` or shuffled controls, whereas `B3` hard filtering (no additional trainable parameters) consistently lifts true 4×4 clear-water retention over `B1` (`+53.6` pts val, `+26.3` pts test on `509×509`, `+45.7` pts on fresh `25`-ROI; `artifacts/figures/demo_b1_vs_b3_509.png`).

## Release Governance & Licensing

- **Repository code:** MIT License (`pyproject.toml`).
- **CloudSEN12+ imagery & labels:** CC0-1.0 Public Domain (`tacofoundation/cloudsen12`, Aybar et al. 2022/2024).
- **ESA WorldCover (`lc10`):** CC BY 4.0 (used solely as an independent water-occurrence evaluation subgroup).
- **Model checkpoints:** Local `.pt` weights are tracked by SHA-256 checksums (`checkpoint_sha256` and `config_sha256`) and validated before loading; external SSL encoders must pass the `verify_and_load_ssl_encoder` band/scale gate.

## Limitations

- Flat-terrain and near-nadir viewing geometry assumptions (omits cloud parallax and terrain elevation).
- Cloud height is unknown; height sweeps (`0.5-8.0 km` initial range) produce candidate envelopes rather than exact height estimates.
- A 509-pixel patch at 10 m resolution (~5.1 km) may lack the source cloud for shadows cast at high solar zenith angles.
- Predicted probabilities are uncalibrated model scores unless explicitly calibrated on validation data.
