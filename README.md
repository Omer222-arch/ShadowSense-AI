# ShadowSense AI

Physics-guided, label-efficient cloud shadow segmentation for Sentinel-2 imagery.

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

## Measured Results (CloudSEN12+ L2A Subset)

All CloudSEN12+ experiments keep `roi_id`, `acquisition_id`, file `sha256`, and spatial footprints strictly disjoint across splits (`manifests/cloudsen12_l2a_manifest.parquet`: 30 train / 10 val / 10 test ROIs at `509×509`; `manifests/cloudsen12_l2a_2000_manifest.parquet`: 12 train / 8 val / 6 test scenes at `2,000×2,000`).

### 1. External Baselines (`B0`) & Labelled `509×509` Runs (`w05`: weighted CE + Dice `0.5`)

- **Operational Sentinel-2 Sen2Cor (`B0_sen2cor_scl`)**:
  - `509×509` (`val` / locked `test`, `n=10` ROIs each): `shadow_iou = 0.1659` (`[0.0832, 0.2396]`) / `0.1827` (`[0.0932, 0.2770]`), `shadow_recall = 0.1679` / `0.1934`, `clear_water_retention = 99.96%` / `99.76%` ([external_b0_509_val.json](artifacts/cloudsen12_eval/external_b0_509_val.json), [locked_test_509_b0.json](artifacts/cloudsen12_eval/locked_test_509_b0.json)).
  - `2,000×2,000` (`val` `n=8` / locked `test` `n=6` scenes): `shadow_iou = 0.1079` / `0.0056` (`[0.0, 0.0249]`), `shadow_recall = 0.1182` / `0.0057`, `clear_water_retention = 99.45%` / `99.02%` ([external_b0_2000_val.json](artifacts/cloudsen12_eval/external_b0_2000_val.json), [locked_test_2000_b0.json](artifacts/cloudsen12_eval/locked_test_2000_b0.json)).
- **CloudSEN12+ Benchmark Reference (`external_unetmobv2_v2`)** *(shares CloudSEN12+ training geography; reference only)*:
  - `509×509` `val` / `test`: `shadow_iou = 0.6732` / `0.6390`, `clear_water_retention = 99.06%` / `97.50%`.
  - `2,000×2,000` `val` / `test`: `shadow_iou = 0.6599` / `0.7171`, `clear_water_retention = 98.80%` / `97.94%`.
- **Supervised `509×509` 25%-Label 3-Seed Evaluation (`seeds 42, 43, 44`, [val_w05_25pct_3seeds.json](artifacts/cloudsen12_eval/val_w05_25pct_3seeds.json), [locked_test_509_w05.json](artifacts/cloudsen12_eval/locked_test_509_w05.json))**:
  - `B1_unet` (`25%`): `val shadow_iou = 0.2681–0.3079` (mean water retention `30.37%`); `test shadow_iou = 0.1995–0.2545` (mean `0.2285`, mean water retention `21.29%`).
  - `B3_hard_geometry` (support-gated hard prior, `25%`): `val shadow_iou = 0.3114–0.3627` (mean water retention `64.41%`, `+34.04` pts vs `B1`); `test shadow_iou = 0.2022–0.2681` (mean `0.2353`, mean water retention `47.19%`, `+25.90` pts vs `B1`).
  - `B4_soft_residual`, `B5_support_only`, `B5_zero_prior`, and `B6_wrong_azimuth` all stayed within `0.004` IoU of `B1_unet` on both `val` (`0.2710–0.3079`) and `test` (`0.1996–0.2548`) across `10%/25%/50%/100%` budgets because Stage-1 U-Net overfit the 30-ROI training split (`best_epoch = 1` in Stage-2) and `509×509` patches frequently lacked the source cloud.
- **`E02` (`B2_ssl_unet`)**: Formally deferred under §7.3 Checkpoint Gate in [experiment_matrix.md](research/experiment_matrix.md) (no verified 6-band L2A MoCo/DeepCluster checkpoint; RGB/ImageNet weights rejected).
- **`E09` CPU Efficiency (`509×509`, [cpu_profile.json](artifacts/cloudsen12_eval/cpu_profile.json))**: Streaming `B4` adds `+8.0%` latency over `B1` (`349.0` vs `323.1 ms/patch`, `1.93M` params, `11.87 MB` peak Python alloc).

### 2. `2,000×2,000` Context Window & 3-Fold OOF Study ([context_study_2000_oof.json](artifacts/cloudsen12_eval/context_study_2000_oof.json), [locked_test_2000_context_oof.json](artifacts/cloudsen12_eval/locked_test_2000_context_oof.json))

- **Geometry Coverage**: Increasing context from `509×509` to `2,000×2,000` increases cloud-source `support` on synthetic tilted geometry (`45°` SZA: `28.61% → 100.0%`, `60°` SZA: `15.21% → 68.99%`) while streaming cuts peak memory from `503.54 MiB` to `91.55 MiB` (`max_abs_diff = 0.0`).
- **Validation OOF (`n=8` scenes, `60` train targets)**: `B1 = 0.6788` (`88.72%` water retention), `B5_zero_prior = 0.7472`, and `B4_soft_residual` rises from `0.7276` (`256px`) to `0.7873` (`509px`, `99.86%` water retention) and `0.7831` (`2,000px`, `99.57%` water retention); however, `B5_support_only` (`0.7945` / `0.7804`) and `B6_wrong_azimuth` (`0.7890`) match `B4` within bootstrap uncertainty (`p = 0.736`).
- **Locked Test OOF (`n=6` scenes, `393,216` valid px, `9,487` water px)**: `B1_unet = 0.3341` (`100.0%` water retention), `B5_zero_prior = 0.3343`, `B4_soft_residual = 0.3919` (`256px`) / `0.5316` (`509px`) / `0.3343` (`2,000px`), while negative controls `B5_support_only` (`0.3552 / 0.3757 / 0.3647`) and `B6_shuffled_cloud` (`0.3844 / 0.5219 / 0.5235`) still match `B4` (`p >= 0.196` across all context sizes). **Failure / Negative-Control Finding:** With `12` train / `6` test large scenes, neither `509×509` nor `2,000×2,000` experiments yet demonstrate statistically significant directional cloud-shadow gain (`B4 > B5_support_only, B6`), whereas support-aware `B3` hard filtering consistently improves clear-water retention on `509×509` (`+25.9` pts test, `+34.0` pts val).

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
