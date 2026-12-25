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
