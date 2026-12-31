# ShadowSense AI — Deep Expert Project Audit

> **Audit Target:** `ShadowSense AI` (`shadowsense v0.1.0`) — Repository state through commit `7640901` (`main`)  
> **Primary Review Scope:** Every architectural module, mathematical formulation, invariant, security & API/UI boundary, manifest & dataset partition, empirical benchmark, statistical test, failure mode, and reproducibility control implemented across the repository.  
> **Quick Navigation:** [README.md](README.md) | [plan.md](plan.md) | [RESEARCH_AND_EVALUATION_DOSSIER.md](RESEARCH_AND_EVALUATION_DOSSIER.md) | [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | [Engineering Compliance Verification](research/pdf_compliance_verification.md)

---

## 1. Executive Verdict & Audit Scorecard

ShadowSense AI is a **research-grade, audit-hardened CPU/GPU prototype** for physics-guided Sentinel-2 cloud-shadow segmentation under constrained annotation budgets (`10%–100%` of small ROI pools). The engineering implementation enforces strict anti-leakage guarantees, mathematically exact fallback paths, path-traversal protections, zero-wrap boundary projection, and true `4×4` water-subgroup accounting.

Crucially, an **honest empirical reading of the audit artifacts** shows a sharp divergence between what the engineering pipeline proves *in favor of* geometric regularization versus what *failed to materialize* as an architecture win under local CPU scale:

1. **What Works & Replicates Out-of-Sample:** A fixed hard geometric mask with **no additional trainable parameters** (`B3_hard_geometry` with frozen `B1_unet` spectral weights and global bias/threshold parity tuned on validation) reduces clear-water shadow false positives on `509×509` imagery—lifting clear-water retention (`CWR`) from **`0.07%–8.42%`** (or **`22.73%`** on seed 42 original test) up to **`20.84%–71.42%`** across `509 val`, `509 test`, an independent **`25`-ROI (`125`-patch)** holdout, and an independent **`15`-ROI (`75`-patch)** confirmation holdout. Across the two new holdouts (`25` and `15` ROIs), `B3` exceeds validation-matched `B1` on both shadow IoU (`+0.0147` to `+0.0390`) and CWR across all `6/6` seed comparisons. **Important nuance:** on the original `509 test` split, seed `44` gives `B3 = 0.2022` vs. validation-matched `B1 = 0.2028` (`-0.0006`), and a **zero-geometry `B3_scene_cloudiness` control** (`mean_cloud_prob < 0.1`, added per the 29 Dec Progress Review) *matches or exceeds* `B3_hard_geometry` on `509 val` (`s42/s44`) and `15-ROI confirm` (`s42/s44`). Thus, filtering helps reliably over `B1`, while the independent contribution of precise solar alignment remains cohort-dependent.
2. **What Fails or Remains Inconclusive Under Current Constraints:**
   - **Trainable residual fusion (`B4_soft_residual`, `1,185` params) collapses near baseline on `509×509` patches:** At `509×509`, mean per-pixel in-bounds source support at `h ∈ [500, 8000] m` (`16` steps) is `0.2130` (`21.3%`) while the **exact zero-support pixel fraction (`support == 0`) is `0.1798` (`18.0%`)** — mean support is the average fraction of observed pixel–height pairs, *not* the complement of zero-coverage pixels. Under frozen-backbone residual fine-tuning (`best_ep = 1` on `s42`), `B4_soft_residual` behaves nearly identically to `B1` (`fusion.delta.2.weight` norm `0.0104`, `|ΔIoU| <= 0.006`).
   - **Out-of-sample `E06` height-step refinement did NOT confirm:** While `100 m` stepping (`76` heights) improved `509 val` shadow IoU from `0.3627 -> 0.3688` (`+0.0061`), it *dropped* slightly on the independent `15`-ROI confirmation holdout (`0.2177 -> 0.2166`, `CWR 71.42% -> 65.71%`).
   - **The `2,000×2,000` OOF context branch (`N = 12 train / 8 val / 6 test` ROIs) is severely underpowered and unstable:** While synthetic calculation confirms full-tile `2,000×2,000` geometry restores spatial support (`12.94% -> 100%` at `zenith=45°`), real `2,000×2,000` OOF validation shows `B5_support_only` (`0.7945`) matching/exceeding `B4_soft_residual` (`0.7873` at `509px`), and `locked_test_2000` suffers severe `B4` collapse at `src=2000` (`0.0114` IoU vs `0.4434` at `src=509`, with zero clear-water pixels in test).
   - **Self-supervised pretraining (`B2_ssl_unet`) is architecturally wired but empirically unexecuted (`ssl_checkpoint: null`).**

### Master Audit Scorecard

| Audit Domain | Score / Rating | Verification Basis | Primary Residual Risk / Gap |
| :--- | :---: | :--- | :--- |
| **Core Package & Modularity** | **9.5 / 10** | `16` modules (`2,776` LOC) in `src/shadowsense/`; clean separation of I/O, geometry, models, metrics, inference | `ResNet18UNet` (`3.55M` params) defined/tested but unused in active CloudSEN12 JSON runs |
| **Geometric Projection Physics** | **9.5 / 10** | Exact solar ray vector (`az`, `zen`), `Affine` inverse mapping, zero-padded shifts (no `np.roll`), `O(H×W)` streaming | Single-layer planar terrain assumption (no DEM parallax correction; assumes zenith `< 80°`) |
| **Data Leakage & Registry Integrity** | **10 / 10** | ROI, `acquisition_id`, & `sha256` isolation enforced in `verify_split_integrity`, `ExperimentRegistry` SQLite constraints | `3` superseded legacy JSONs lack `provenance` headers; active JSONs all carry git hash + manifest digest |
| **Evaluation & Statistical Rigor** | **9.0 / 10** | True `4×4` water confusion (`CWR`), ROI-cluster paired bootstrap (`B4`/`B3` vs controls), matched-threshold `B1` (`-b*`) | Small ROI counts (`N=10` `509` test, `N=6`/`8` `2k`) limit power (`p > 0.05` on many IoU deltas) |
| **API, UI & Path Security** | **9.0 / 10** | FastAPI + Streamlit share `run_patch_inference`; `404` on unknown artifacts/patches, `.is_relative_to` boundary, `MAX_RASTER_DIM=4096` | Research prototype without auth/TLS/rate-limiting (`mode="research_prototype"`, local bind) |
| **Clean-Rebuild & Test Coverage** | **10 / 10** | `requirements.lock` (`80` pkgs), `verify_clean_rebuild.py` (`PASS`, `51` files), `30` pytest + `6` audit tests | CPU-only host limits training epochs/backbones (`base_channels=32` U-Net only) |

---

## 2. Complete Repository, Environment & Artifact Inventory

### 2.1 Runtime & Packaging (`pyproject.toml` & `requirements.lock`)

- **Package Metadata:** `shadowsense` `v0.1.0` (`MIT` license, `requires-python >=3.11,<3.14`), editable install via `pip install -e .[dev,ingest]`.
- **Runtime Dependencies:** `numpy`, `pandas`, `pyarrow`, `pyyaml`, `rasterio`, `torch`, `fastapi`, `uvicorn`, `pydantic`, `streamlit`, `matplotlib`, `pillow`.
- **Optional Extras:** `dev` (`pytest`, `httpx`), `ingest` (`tacoreader`, `aiohttp`).
- **Environment Reproducibility:** `requirements.lock` pins exactly **`80` packages** generated from the verified Python `.venv` environment on Windows (`cuda: False`, CPU inference verified).

### 2.2 Complete Codebase Line-Count & Responsibility Matrix

#### Core Library (`src/shadowsense/` — `16` files, `2,776` lines)
| File | Lines | Core Symbols & Verified Responsibilities |
| :--- | :---: | :--- |
| [src/shadowsense/\_\_init\_\_.py](src/shadowsense/__init__.py) | 3 | Package root metadata export (`__version__`). |
| [src/shadowsense/data/\_\_init\_\_.py](src/shadowsense/data/__init__.py) | 71 | Public data subpackage exports (`CLEAR`..`IGNORE`, loaders, registry). |
| [src/shadowsense/data/loader.py](src/shadowsense/data/loader.py) | 392 | Class codes (`CLEAR=0`, `THICK_CLOUD=1`, `THIN_CLOUD=2`, `SHADOW=3`, `IGNORE=255`), `EXPECTED_BANDS=('B02','B03','B04','B08','B11','B12')`, `BAND_ALIASES`, `RasterMetadata`, `PatchSample`, `read_geotiff`, `write_geotiff`, `reproject_to_grid` (`Resampling.bilinear` default), train-only `compute_channel_stats`, `normalize_bands`. |
| [src/shadowsense/data/cloudsen12.py](src/shadowsense/data/cloudsen12.py) | 199 | Real CloudSEN12 L2A dataset adapters, solar angle parsing (`sun_azimuth`, `sun_zenith`, `sun_angle_valid`), band alignment, & TACO metadata handling. |
| [src/shadowsense/data/registry.py](src/shadowsense/data/registry.py) | 372 | `REQUIRED_MANIFEST_COLUMNS`, `verify_split_integrity`, `compute_manifest_digest`, `get_git_revision`, `collect_run_provenance`, `nested_train_groups` (nested ROI splits `10% ⊂ 25% ⊂ 50% ⊂ 100%`), `ExperimentRegistry` SQLite schema (`roi`, `patch`, `run` with foreign keys + 64-char SHA-256 `CHECK`). |
| [src/shadowsense/geometry/\_\_init\_\_.py](src/shadowsense/geometry/__init__.py) | 25 | Geometry exports (`DEFAULT_HEIGHTS_M`, `prior`, `prior_with_support`, `prior_from_transform`, etc.). |
| [src/shadowsense/geometry/projection.py](src/shadowsense/geometry/projection.py) | 392 | `validate_geometry`, `validate_heights`, `compute_displacement_pixels`, in-place `_shift_accumulate_max_and_support` & `_shift_accumulate_weighted_and_support`, `prior_with_support`, `prior`, `prior_from_transform` (rejects geographic/degree CRS), `prior_batch`, `shuffle_cloud_map`, `block_shuffle_cloud_map`, `detect_off_patch_context`. |
| [src/shadowsense/models/\_\_init\_\_.py](src/shadowsense/models/__init__.py) | 19 | Model exports (`ShadowSenseModel`, `ShadowFusion`, `MaskedSegmentationLoss`, etc.). |
| [src/shadowsense/models/unet.py](src/shadowsense/models/unet.py) | 165 | `_ConvBlock`, `_ResBlock`, `_pad_to_multiple(..., multiple=8)`, `UNet`, `ResNet18UNet`, `build_backbone`. |
| [src/shadowsense/models/fusion.py](src/shadowsense/models/fusion.py) | 226 | `MODEL_VARIANTS` (`8` modes), `ShadowFusion` (`1,185` params, zero-init, NaN-safe + exact zero-support/missing-angle identity gating), `ShadowSenseModel`. |
| [src/shadowsense/models/losses.py](src/shadowsense/models/losses.py) | 98 | `compute_class_weights` (train-only inverse frequency clipped `[0.1, 10.0]` normalized to mean `1.0`), `MaskedSegmentationLoss` (`ignore_index=255` CE + optional soft Dice over valid classes). |
| [src/shadowsense/models/ssl.py](src/shadowsense/models/ssl.py) | 76 | `SSLCheckpointMetadata`, `verify_and_load_ssl_encoder` (blocks ImageNet weights, band mismatches, & scale mismatches). |
| [src/shadowsense/evaluation/\_\_init\_\_.py](src/shadowsense/evaluation/__init__.py) | 18 | Evaluation exports (`ConfusionAccumulator`, bootstrap utilities). |
| [src/shadowsense/evaluation/metrics.py](src/shadowsense/evaluation/metrics.py) | 237 | `update_confusion` (tracks `invalid_predictions`), `compute_water_report` (true `4×4` water matrix: `clear_water_retention`, `clear_water_lost_to_shadow`, `water_fp_rate`, etc.), `compute_metrics_from_confusion`, `ConfusionAccumulator`. |
| [src/shadowsense/evaluation/bootstrap.py](src/shadowsense/evaluation/bootstrap.py) | 99 | `roi_bootstrap_ci` & `paired_roi_bootstrap` (ROI-cluster resampling over exact `common_rois`; two-sided paired `p_value`). |
| [src/shadowsense/inference.py](src/shadowsense/inference.py) | 384 | `MAX_RASTER_DIM=4096`, `InferenceResult`, `load_model_from_checkpoint`, `resolve_registered_artifact` (`.is_relative_to` sandbox guard), `resolve_checkpoint`, `run_patch_inference` (atomic GeoTIFF/JSON export + `ExperimentRegistry` update). |

#### Service, UI, Test & Execution Layers
- **Service & UI (`3` files, `425` lines):** [api/\_\_init\_\_.py](api/__init__.py) (`1` line), [api/app.py](api/app.py) (`146` lines), [dashboard/app.py](dashboard/app.py) (`278` lines).
- **Test Suites (`7` test files, `1,137` lines):**
  - [tests/test_geometry.py](tests/test_geometry.py) (`163` lines)
  - [tests/test_data_registry.py](tests/test_data_registry.py) (`176` lines)
  - [tests/test_models_metrics.py](tests/test_models_metrics.py) (`252` lines)
  - [tests/test_cloudsen12_ingest.py](tests/test_cloudsen12_ingest.py) (`108` lines)
  - [tests/test_phase_d_setup.py](tests/test_phase_d_setup.py) (`165` lines)
  - [tests/test_e2e_api.py](tests/test_e2e_api.py) (`173` lines)
  - [docs/shadowsense_water_audit.py](docs/shadowsense_water_audit.py) (`100` lines, `6` unit audit tests)
- **CLI Experiment & Audit Scripts (`15` scripts, `4,404` lines):** [train.py](scripts/train.py) (`490`), [evaluate.py](scripts/evaluate.py) (`176`), [export.py](scripts/export.py) (`42`), [audit.py](scripts/audit.py) (`352`), [ingest_cloudsen12.py](scripts/ingest_cloudsen12.py) (`321`), [run_phase_d.py](scripts/run_phase_d.py) (`162`), [run_audit_p1.py](scripts/run_audit_p1.py) (`424`), [eval_external_baselines.py](scripts/eval_external_baselines.py) (`204`), [eval_height_sensitivity.py](scripts/eval_height_sensitivity.py) (`172`), [eval_fresh_holdout.py](scripts/eval_fresh_holdout.py) (`365`), [context_experiment.py](scripts/context_experiment.py) (`632`), [profile_cpu.py](scripts/profile_cpu.py) (`128`), [generate_figures.py](scripts/generate_figures.py) (`487`), [demo.py](scripts/demo.py) (`275`), [verify_clean_rebuild.py](scripts/verify_clean_rebuild.py) (`174`).

### 2.3 YAML Configuration Matrix (`configs/` — `9` files)

| Config File | Variant | Key Verified Hyperparameters |
| :--- | :--- | :--- |
| [configs/baseline.yaml](configs/baseline.yaml) | `B1_unet` | `backbone=unet, base_channels=32, lr=5e-4, epochs=20, patience=5, crop_size=256, radiometric_scale=10000.0` |
| [configs/baseline_2000_weighted.yaml](configs/baseline_2000_weighted.yaml) | `B1_unet` | `crops_per_patch=8, use_class_weights=True, dice_weight=0.5, epochs=20, patience=6` |
| [configs/hard_geometry.yaml](configs/hard_geometry.yaml) | `B3_hard_geometry` | `freeze_backbone=True, epochs=1, heights_m=[500..8000], combine="max"` (eval-only zero-param branch) |
| [configs/hybrid.yaml](configs/hybrid.yaml) | `B4_soft_residual` | `freeze_backbone=True, heights_m=[500..8000], combine="max"` |
| [configs/zero_prior.yaml](configs/zero_prior.yaml) | `B5_zero_prior` | `freeze_backbone=True, heights_m=[500..8000], combine="max"` |
| [configs/support_only.yaml](configs/support_only.yaml) | `B5_support_only` | `freeze_backbone=True, heights_m=[500..8000], combine="max"` |
| [configs/wrong_azimuth.yaml](configs/wrong_azimuth.yaml) | `B6_wrong_azimuth` | `freeze_backbone=True, heights_m=[500..8000], combine="max"` (`+180°` azimuth) |
| [configs/shuffled_cloud.yaml](configs/shuffled_cloud.yaml) | `B6_shuffled_cloud` | `freeze_backbone=True, heights_m=[500..8000], combine="max"` |
| [configs/ssl.yaml](configs/ssl.yaml) | `B2_ssl_unet` | `ssl_checkpoint=None, lr=3e-4` (**not executed empirically**) |

---

## 3. Deep Technical Verification: Mathematics, Models & Invariants

### 3.1 Physical Solar Projection Model (`geometry/projection.py`)

Given solar azimuth $\alpha \in [0, 360)^\circ$ (clockwise from North toward the sun) and solar zenith $\theta \in [0, 80)^\circ$ from vertical, a cloud element at altitude $h \in H = \{500, 1000, \dots, 8000\}\text{ m}$ casts its geometric shadow at ground distance:

$$d(h) = h \tan(\theta)$$

Since sunlight travels *away* from the sun ($\alpha + 180^\circ$), the East and North world displacements are:

$$\Delta x = -d \sin(\alpha), \qquad \Delta y = -d \cos(\alpha)$$

1. **Affine Transform vs. Axis-Aligned Mode:**
   - When a GDAL/rasterio `Affine` matrix `(a, b, c, d, e, f)` is passed (and `CRS` is verified non-geographic), `compute_displacement_pixels` solves the linear Jacobian `[a, b; d, e]` (`det = a*e - b*d`) to map $(\Delta x, \Delta y) \mapsto (\Delta c, \Delta r)$, automatically accounting for rotated rasters or inverted y-axes (`e < 0`).
   - Otherwise, row displacement is $\Delta r = -\Delta y / p_y = (d \cos \alpha) / p_y$ and column displacement is $\Delta c = \Delta x / p_x = (-d \sin \alpha) / p_x$, rounded to nearest integer pixel shifts.
2. **Zero-Padded Boundary Semantics (No Periodic Wrapping):** `_shift_accumulate_max_and_support` and `_shift_accumulate_weighted_and_support` compute source/destination slice intersections (`src_r0:src_r1 -> dst_r0:dst_r1`). Pixels whose shifted source coordinate falls outside the patch or outside `valid_mask` leave `prior_acc` untouched (contributing `0` cloud probability and `0` to `support_acc`). Thus `np.roll` periodic wraparound artifacts are impossible.
3. **In-Place $O(H \times W)$ Streaming Memory:** Instead of allocating `(len(H), H, W)` tensors (`16 × 2000 × 2000 × 4 B ≈ 256 MB` or `76 × 2000 × 2000 × 4 B ≈ 1.22 GB`), `prior_with_support` reuses two `float32 (H, W)` buffers (`prior_acc`, `support_acc`), outputting `support_map = support_acc / len(heights)` in `[0, 1]`.

### 3.2 Model Architectures, Parameter Accounting & Exact Fallback Math (`models/`)

Verified exact parameter counts (`in_channels=6`, `num_classes=4`, `base_channels=32`):
- **`UNet` (`1,927,972` params):** Verified directly from checkpoint/model inspection (`base_channels=32`, `groups=1`): 3 encoder stages **`[32, 64, 128]`** (`enc1: 6->32->32`, `enc2: 32->64->64`, `enc3: 64->128->128`), **`bottleneck: 128->256->256`** (`base_channels * 8 = 256`, *not* `512`), 3 transposed-conv decoder stages `[256->128, 128->64, 64->32]`, and `head: Conv2d(32, 4, k=1)`. Arbitrary-size input handling via `_pad_to_multiple(..., multiple=8)`. Used for **all** active CloudSEN12 training & evaluation runs.
- **`ResNet18UNet` (`3,549,796` params):** Residual `_ResBlock` stem/stages `[32, 64, 128, 256]`, bilinear U-Net decoder. Intended for `B2_ssl_unet`, strictly blocked from ImageNet weight initialization via `verify_and_load_ssl_encoder` (`models/ssl.py`, requiring matching `band_order` and `radiometric_scale`).
- **`ShadowFusion` (`1,185` params):** Operates on an 8-channel concatenation:
  `x = [baseline_logits (4 ch), prior_map (1 ch), support_map (1 ch), nir_band B08 (1 ch), available_flag (1 ch)]` -> `Conv2d(8, 16, kernel_size=3, padding=1)` (`1,168` params) -> `ReLU` -> `Conv2d(16, 1, kernel_size=1)` (`17` params, weights and bias **zero-initialized**).
- **Exact Identity Fallback Invariant (`B4`/`B5`/`B6` and `B3`):**
  - `ShadowFusion` produces additive residual `delta = nan_to_num(head(x))` applied ONLY to channel `3` (`shadow`) under mask `active = (available > 0.5) & (support > 0.0)`. Elsewhere (`available == 0` or `support == 0`), `torch.where` forces exact bitwise equality `logits == baseline_logits`.
  - `B3_hard_geometry` applies `-hard_mask_penalty` (**default `1e4` = `-10,000.0`** in [src/shadowsense/models/fusion.py](src/shadowsense/models/fusion.py#L88)) to `baseline_logits[:, 3:4]` only where `active & (prior <= 0.1)`. Across **all `12/12` cohort-seed runs** in [progress_review_diagnostics.json](artifacts/cloudsen12_eval/progress_review_diagnostics.json), `-10.0` vs. `-10,000.0` yields **`0` changed pixels** (`diff_pixels_penalty_10_vs_10000 = 0`).
  - **Audited Proof (`p1_diagnostics.json`, seeds `42, 43, 44`):** Both `B3` and `B4` report **`max_abs_diff = 0.0`** under missing angles and zero-support patches across all 3 seeds (`exact_identity_verified: true`). In the `2,000×2,000` OOF and locked test runs, regions with zero support also verified `max_abs_diff_zero_support = 0.0`.

### 3.3 Loss Function & Class Imbalance (`models/losses.py` & `scripts/train.py`)

- **Standard Pilot Config (`configs/baseline.yaml`):** Unweighted Cross-Entropy (`ignore_index=255`, `dice_weight=0.0`, `use_class_weights=False`).
- **Active Weighted `w05` & `2,000×2,000` Runs (`w05_*`, `fixedsub_*`, `configs/baseline_2000_weighted.yaml`):** Verified directly from checkpoint `config` dicts — **all `w05_*` runs in §5.1–§5.3 used `use_class_weights=True`, `dice_weight=0.5`, `lr=0.0005`**, where `compute_class_weights` estimates `total / (4 * count_c)` strictly on **training targets**, clipped to `[0.1, 10.0]` and normalized to mean `1.0`, combined with soft Dice over classes present in the target batch.
- **Training Geometry Caution:** `PatchDataset.__getitem__` performs random `256×256` spatial crops (`augment=True`) without spatial flips/rotations, preserving raster-aligned solar azimuth/zenith correspondence.

### 3.4 Metrics, True `4×4` Water Accounting & Bootstrap Inference (`evaluation/`)

- **`ConfusionAccumulator` (`evaluation/metrics.py`):** Builds global and per-ROI `(4, 4)` confusion matrices for all valid pixels (`target != 255`) and separately for valid water pixels (`water_mask == True`). Out-of-range predictions increment `invalid_predictions` rather than silently corrupting metrics.
- **Exact Water Metrics:**
  - `clear_water_retention = M_water[CLEAR, CLEAR] / sum(M_water[CLEAR, :])`
  - `clear_water_lost_to_shadow = M_water[CLEAR, SHADOW] / sum(M_water[CLEAR, :])`
  - `water_fp_rate = false_shadow_on_water / reference_nonshadow_water` (distinct from legacy proxy `water_shadow_proxy`).
- **Paired ROI-Cluster Bootstrap (`evaluation/bootstrap.py`):** Resamples ROIs *with replacement* (`n_bootstrap` = `500` in evaluation JSONs, `1000` default) and aggregates global confusion matrices across sampled ROIs (`common_rois` verified identical across compared models). Computes percentile 95% CIs and two-sided bootstrap `p_value = 2 * min(P(diff <= 0), P(diff >= 0))`.

---

## 4. Security, Data Contracts, Registry & API/UI Parity Audit

### 4.1 Dataset Manifest Schema & Partition Integrity (`manifests/` & `registry.py`)

All `5` Parquet manifests share the exact `15`-column schema:
`['patch_id', 'roi_id', 'acquisition_id', 'split', 'label_type', 'image_uri', 'label_uri', 'water_mask_uri', 'crs', 'transform', 'shape', 'sun_azimuth', 'sun_zenith', 'sun_angle_valid', 'sha256']`.

| Manifest | Patches | ROIs | Splits (Patches) | Shadow Pixels | Water Pixels | Digest (`sha256` prefix) |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| [cloudsen12_l2a_manifest.parquet](manifests/cloudsen12_l2a_manifest.parquet) | 250 | 50 | `train=150, val=50, test=50` (`30/10/10` ROIs) | 6,343,802 | 4,564,810 | `2a746a72...` |
| [cloudsen12_l2a_2000_manifest.parquet](manifests/cloudsen12_l2a_2000_manifest.parquet) | 26 | 26 | `train=12, val=8, test=6` | 13,865,014 | 9,610,990 | `17e50524...` |
| [cloudsen12_l2a_fresh_holdout_manifest.parquet](manifests/cloudsen12_l2a_fresh_holdout_manifest.parquet) | 125 | 25 | `test=125` (`25` disjoint ROIs) | 2,964,690 | 4,329,020 | `93a1c8a4...` |
| [cloudsen12_l2a_e06_confirm_manifest.parquet](manifests/cloudsen12_l2a_e06_confirm_manifest.parquet) | 75 | 15 | `test=75` (`15` disjoint ROIs) | 1,936,801 | 1,328,840 | `c96a6165...` |
| [smoke_manifest.parquet](manifests/smoke_manifest.parquet) | 16 | 8 | `train=8, val=4, test=4` | — | — | `8663dd7f...` |

**Verified Invariants Across Real Manifests:** `missing_or_invalid_angles = 0`, `valid_angle_rate = 1.0`, `ignore (255) = 0`, `cross_split_roi_overlap = 0`, `has_nonnull_acquisition_ids = true`, `sha256` content deduplication enforced across splits, and nested training budgets (`10% = 3 ROIs / 15 patches`, `25% = 8 / 40`, `50% = 15 / 75`, `100% = 30 / 150` on `509×509`). Note a **subtle schema detail in `verify_split_integrity`**: `require_acquisition_id` defaults to `False` unless explicitly requested, though all `5` active manifests carry non-null `acquisition_id` values.

### 4.2 Service API, Security Boundaries & UI Parity (`api/app.py`, `dashboard/app.py`, `inference.py`)

- **Shared Execution Service:** Both FastAPI (`api/app.py`) and Streamlit (`dashboard/app.py`) call `shadowsense.inference.run_patch_inference` rather than duplicating preprocessing or geometry logic.
- **Endpoints Audited (`api/app.py`):**
  - `GET /health` -> returns `status`, `mode="research_prototype"`, `checkpoint_count`.
  - `GET /patches`, `GET /patches/{patch_id}` -> queries manifest (with `404` on unknown patch, `503` if manifest missing).
  - `POST /predict` -> runs inference for `{patch_id, model_id, include_eval}`; rejects path escapes / missing checkpoints with `404`, raster dimensions `> MAX_RASTER_DIM (4096)` cleanly (`ValueError -> 422/400` vs internal exceptions returning `500`), returns CRS/affine, `geometry_status`, `context_coverage`, `zero_support_fraction`, `partial_context`, `partial_context_warning`, and `mask`/`probability` artifact IDs.
  - `GET /runs/{run_id}` & `GET /artifacts/{artifact_id}` -> queries `artifacts/exports/` and `artifacts/artifact_index.json`; `resolve_registered_artifact` explicitly verifies `resolved.is_relative_to(root_dir)`, blocking `../` traversal escapes and returning `404` for unregistered IDs.
- **Dashboard Fidelity:** [dashboard/app.py](dashboard/app.py) surfaces explicit warning banners for `spectral_fallback` / `spectral_only` and `partial_context`, renders extent-aligned plots of RGB, discrete 4-class predictions (plus `nodata=255`), geometry candidate prior, **in-bounds spatial support**, uncalibrated shadow score, reference error map, Clear-Water Retention, and GeoTIFF/JSON export buttons.

---

## 5. Exhaustive Empirical Audit Across All Experimental Suites

### 5.1 Pilot `509×509` 3-Seed Evaluation (`25%` Label Budget = `8` Train ROIs / `40` Patches)

Sources: [val_w05_25pct_3seeds.json](artifacts/cloudsen12_eval/val_w05_25pct_3seeds.json), [locked_test_509_w05.json](artifacts/cloudsen12_eval/locked_test_509_w05.json), [p1_diagnostics.json](artifacts/cloudsen12_eval/p1_diagnostics.json) (`val`: `10` ROIs / `12,954,050` valid px / `658,855` clear water px; `test`: `10` ROIs / `12,954,050` valid px).

| Variant | Val `s42` IoU (CWR) | Val `s43` IoU (CWR) | Val `s44` IoU (CWR) | Locked Test `s42` IoU (CWR) | Locked Test `s43` IoU (CWR) | Locked Test `s44` IoU (CWR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1_unet` (default argmax)** | 0.3079 (0.47%) | 0.2681 (0.34%) | 0.2913 (0.61%) | 0.2545 (22.73%) | 0.2315 (0.23%) | 0.1995 (0.11%) |
| **`B1_recall_matched` (`-b*`)** | 0.3029 (0.55%) | 0.2686 (0.34%) | 0.2877 (0.63%) | 0.2610 (23.05%) | 0.2311 (0.24%) | 0.2028 (0.13%) |
| **`B3_hard_geometry` (calibrated)** | **0.3627 (58.19%)** | **0.3114 (47.89%)** | **0.3459 (56.20%)** | **0.2681 (58.09%)** | **0.2356 (20.84%)** | **0.2022 (23.43%)** |
| **`B3_wrong_azimuth` (`+180°`)** | 0.3419 (41.50%) | 0.2870 (25.01%) | 0.3218 (38.29%) | 0.2579 (50.77%) | 0.2337 (16.85%) | 0.1985 (22.28%) |
| **`B3_shuffled_cloud`** | 0.3349 (29.33%) | 0.2852 (19.56%) | 0.3154 (26.44%) | 0.2588 (35.82%) | 0.2311 (3.06%) | 0.1992 (4.59%) |
| **`B4_soft_residual`** | 0.3079 (0.47%) | 0.2714 (0.39%) | 0.2913 (0.61%) | 0.2547 (22.74%) | 0.2303 (0.24%) | 0.1996 (0.11%) |
| **`B5_support_only`** | 0.3079 (0.47%) | 0.2698 (0.37%) | 0.2913 (0.61%) | — | — | — |
| **`B5_zero_prior`** | 0.3079 (0.47%) | 0.2704 (0.37%) | 0.2913 (0.61%) | — | — | — |
| **`B6_wrong_azimuth`** | 0.3079 (0.47%) | 0.2710 (0.37%) | 0.2913 (0.61%) | — | — | — |

- **Locked Test Scaling Across Budgets (Seed 42 `B1` vs `B3`):** `10%` (`0.2647 -> 0.2647`, CWR `21.98%`), `25%` (`0.2545 -> 0.2681`, CWR `22.73% -> 58.09%`), `50%` (`0.2374 -> 0.2394`), `100%` (`0.2578 -> 0.2593`, CWR `17.84% -> 31.09%`).
- **`P1` Diagnostic Proofs:**
  1. **Not Just Threshold Calibration:** Matching `B1`'s global shadow threshold to `B3`'s validation recall (`bias = -0.301, -0.031, -0.130` for seeds `42, 43, 44`) barely alters `B1`'s water loss (`CWR` stays `0.34%–0.63%` on val), proving `B3`'s gain (`+0.0428` to `+0.0599` IoU on val; `+47 to +58 pp` CWR) comes from spatial filtering rather than global bias shifting.
  2. **Paired ROI-Cluster CIs (`N=10` ROIs):** On `509 val`, `B3 vs B1_matched` deltas are `+0.0599` (`[-0.0201, 0.0919], p=0.464`), `+0.0428` (`[-0.0090, 0.0753], p=0.444`), `+0.0582` (`[-0.0090, 0.0858], p=0.504`). On `509 test`, `s42 B3 vs wrong_azimuth` reaches `+0.0102` (`[0.0026, 0.0192], p=0.004`). With only `N=10` ROIs per split, individual-seed IoU p-values generally exceed `0.05` despite consistent directional water preservation.
- **Fixed-Subset (`sampling_seed=42`) Anomaly Audit ([val_w05_fixedsub_25pct_3seeds.json](artifacts/cloudsen12_eval/val_w05_fixedsub_25pct_3seeds.json) & [locked_test_509_w05_fixedsub.json](artifacts/cloudsen12_eval/locked_test_509_w05_fixedsub.json)):** Separating initialization seed from ROI-sampling seed leaves `B1` (`0.3079, 0.3199, 0.3161` val; `0.2545, 0.2648, 0.2588` test) consistent, and `s43 B3` reaches **`0.3778` val (`CWR 58.78%`)** / **`0.2909` test (`CWR 62.48%`)**. **However, in `fixedsub` seed 44, `B3_hard_geometry` equals `B1_unet` identically (`0.3161` val, `0.2588` test, `CWR 0.00%`)** — an audited seed-specific degeneracy that must be inspected in `s44` cloud-mask outputs before relying on single-seed checkpoints.

### 5.2 Independent Geographical Holdouts (`25` ROIs / `125` Patches & `15` ROIs / `75` Patches)

Sources: [fresh_holdout_25rois_eval.json](artifacts/cloudsen12_eval/fresh_holdout_25rois_eval.json) (`32,385,125` valid px, `4,329,020` water px), [e06_confirm_15rois_baseline.json](artifacts/cloudsen12_eval/e06_confirm_15rois_baseline.json) (`19,431,075` valid px, `1,328,840` water px).

| Evaluation Suite | Seed | `B1_unet` IoU (CWR) | `B1_matched` IoU (CWR) | `B3_hard_geo` IoU (CWR) | `B3_wrong_az` IoU (CWR) | `B3_shuffled` IoU (CWR) | `B3 vs Shuffled` (95% CI, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fresh `25`-ROI Holdout** | 42 | 0.2337 (3.96%) | 0.2376 (8.42%) | **0.2766 (61.44%)** | 0.2639 (58.86%) | 0.2620 (53.06%) | `+0.0145 [-0.0011, 0.0254], p=0.060` |
| **Fresh `25`-ROI Holdout** | 43 | 0.2428 (0.17%) | 0.2435 (0.18%) | **0.2680 (37.74%)** | 0.2595 (38.34%) | 0.2618 (32.72%) | `+0.0062 [-0.0005, 0.0120], p=0.072` |
| **Fresh `25`-ROI Holdout** | 44 | 0.2220 (0.43%) | 0.2237 (0.45%) | **0.2522 (46.87%)** | 0.2406 (45.67%) | 0.2403 (38.60%) | `+0.0119 [0.0004, 0.0211], p=0.032` |
| **`E06` `15`-ROI Confirm** | 42 | 0.1902 (0.11%) | 0.1919 (0.14%) | **0.2177 (71.42%)** | 0.2179 (75.13%) | **0.2225** (72.28%) | `-0.0048 [-0.0172, 0.0059], p=0.448` |
| **`E06` `15`-ROI Confirm** | 43 | 0.1682 (0.07%) | 0.1689 (0.08%) | **0.1878 (40.38%)** | 0.1848 (38.65%) | 0.1866 (38.96%) | `+0.0011 [-0.0078, 0.0098], p=0.864` |
| **`E06` `15`-ROI Confirm** | 44 | 0.1825 (0.07%) | 0.1844 (0.08%) | **0.1991 (68.45%)** | 0.1955 (69.26%) | 0.1997 (68.69%) | `-0.0006 [-0.0116, 0.0119], p=0.864` |

- **Expert Interpretation:** On the larger `25`-ROI holdout, `B3` cleanly beats *every* baseline and physics-broken control on all `3` seeds (`+0.0245 to +0.0390` over `B1_matched`, `CWR` jumping `+37.6 to +53.0 pp`). On the `15`-ROI confirm set, `B3` still dramatically improves over `B1` (`CWR 0.08%–0.14% -> 40.38%–71.42%`), **but `B3_wrong_azimuth` and `B3_shuffled_cloud` perform comparably (`±0.005` IoU)** — showing that on scenes where predicted clouds are dense enough across the patch, *any* cloud-presence prior acts partly as a global false-shadow suppressor regardless of exact ray azimuth.

### 5.3 Height-Grid & Combination Mode Audit (`E06` Sweeps)

Sources: [e06_height_sensitivity.json](artifacts/cloudsen12_eval/e06_height_sensitivity.json) (`509 val`) & [e06_100m_confirm_15rois.json](artifacts/cloudsen12_eval/e06_100m_confirm_15rois.json) (`15-ROI confirm`, seed 42).

| Sweep (`combine`, `range`, `n_heights`) | `509 val` `sup` | `509 val` `B3` IoU (CWR) | `15-ROI` `sup` | `15-ROI` `B3` IoU (CWR) |
| :--- | :---: | :---: | :---: | :---: |
| `low_0.5_4km_8pts_max` (`8`) | 0.3889 | 0.3631 (58.44%) | 0.4184 | 0.2170 (71.42%) |
| `sparse_0.5_8km_4pts_max` (`4`) | 0.2333 | 0.3534 (50.83%) | 0.2597 | 0.2122 (59.13%) |
| `default_0.5_8km_16pts_max` (`16`, **500 m**) | 0.2130 | 0.3627 (58.19%) | 0.2410 | **0.2177 (71.42%)** |
| `dense_0.5_8km_31pts_250m_max` (`31`, 250 m) | 0.2058 | 0.3665 (57.70%) | 0.2343 | 0.2170 (68.48%) |
| `fine_0.5_8km_76pts_100m_max` (`76`, **100 m**) | 0.2014 | **0.3688** (57.41%) | 0.2303 | 0.2166 (65.71%) |
| `wide_0.5_12km_24pts_max` (`24`, 12 km) | 0.1452 | 0.3627 (58.19%) | 0.1642 | 0.2177 (71.42%) |
| `default_0.5_8km_16pts_mean` (`16`, **mean**) | 0.2130 | 0.2663 (69.44%) | 0.2410 | **0.1729** (`rec=0.2724`) |
| `default_0.5_8km_16pts_weighted` (`16`, **weighted**) | 0.2130 | 0.2747 (65.77%) | 0.2410 | **0.1779** (`rec=0.2883`) |

- **Audited Findings:** (1) `B4` stays invariant (`0.3079` on `509 val`, `0.1903` on `15-ROI`) across all height grids because the frozen `B4` residual head learned to ignore the prior channel; (2) `mean` and `weighted` aggregation hurt `B3` severely (`-0.045 to -0.096` IoU) by diluting peak cloud probability over empty altitudes and killing shadow recall (`0.4474 -> 0.2724` on `15-ROI`); (3) the `100 m` height gain observed on `509 val` (`+0.0061`) **failed to replicate** out-of-sample (`-0.0011` on `15-ROI`), retaining `500 m` (`16` steps) as the justified default.

### 5.4 Wide-Context `2,000×2,000` OOF Context Study & Locked Test Audit

Sources: [context_study_2000_oof.json](artifacts/cloudsen12_eval/context_study_2000_oof.json) (`val`: `8` scenes, `60` train target samples via 3-fold OOF over `12` train ROIs) and [locked_test_2000_context_oof.json](artifacts/cloudsen12_eval/locked_test_2000_context_oof.json) (`test`: `6` scenes, zero clear-water pixels -> `cwr=N/A`). Central target crop is `256×256` inside source context windows of `{256, 509, 2000}`.

1. **Theoretical / Synthetic Support Gain (`prior_with_support` verification):** At `zenith=30°`, spatial support jumps `24.63% (256px) -> 51.86% (509px) -> 100.0% (2000px)`. At `zenith=45°`: `12.94% -> 28.61% -> 100.0% (+71.39 pts)`. At `zenith=60°`: `6.15% -> 15.21% -> 68.99% (+53.78 pts)`.
2. **Real `2,000×2,000` OOF Results — Audited Instability & Underpowering:**
   - **OOF Val (`8` scenes; only `3` contain shadows and only `2` contain water):** `B1_unet=0.6788 (CWR 64.65%)`, `B3=0.6788`, `B5_zero_prior=0.7472 (CWR 71.35%)`. At `src=509`, `B4=0.7873 (CWR 71.92%)` trails `B5_support_only=0.7945 (CWR 71.76%)` (`diff=-0.0072, p=1.0`). At `src=2000`, `B4=0.7831` sits below `B6_wrong_azimuth=0.7890` (`B4 vs support_only: +0.0028, p=0.736`).
   - **Locked Test (`6` scenes; `cwr=N/A`):** `B1=0.3341`, `B3=0.3341`, `B5_zero_prior=0.0252`. At `src=509`, `B4=0.4434` (`+0.0677` over `B5_support_only=0.3757`, `p=0.684`). **However, at `src=2000`, `B4` collapses to `0.0114` (`rec=0.0114`) alongside `B5_support_only=0.0816` and `B6_wrong_azimuth=0.0290`, while `B6_shuffled_cloud` stays `0.3626`!**
   - **Expert Diagnosis:** With only `12` train / `8` val / `6` test `2,000×2,000` scenes trained using `use_class_weights=True, dice_weight=0.5`, the small fusion head (`1,185` params) overfits scene-level base-rate/threshold shifts (`B5_zero_prior` swings from `0.7472` val to `0.0252` test) and fails catastrophically out-of-distribution on `src=2000` test support distribution.

### 5.5 External Baselines (`B0` Sen2Cor SCL & Upper Reference) & CPU Latency (`E09`)

Sources: [external_b0_509_val.json](artifacts/cloudsen12_eval/external_b0_509_val.json), [locked_test_509_b0.json](artifacts/cloudsen12_eval/locked_test_509_b0.json), [external_b0_2000_val.json](artifacts/cloudsen12_eval/external_b0_2000_val.json), [locked_test_2000_b0.json](artifacts/cloudsen12_eval/locked_test_2000_b0.json), [cpu_profile.json](artifacts/cloudsen12_eval/cpu_profile.json).

- **`B0_sen2cor_scl` (ESA L2A Scene Classification):** Shows extreme precision (`0.7678–0.9309` on `509`, `0.8560` on `25-ROI`) and high clear-water retention (`87.70%–98.41%`), **but misses >80% of real shadows** (`509 val/test` IoU **`0.1659 / 0.1827`**, recall `16.79% / 19.34%`; `25-ROI` IoU **`0.1701`**, recall `17.51%`; `2k val/test` IoU **`0.1079 / 0.0056`**). Note: `external_b0_2000_val.json` records `invalid_predictions = 2,574,094`, **exact match** to aggregated native ESA Sen2Cor SCL code **`0` (No Data) = `2,574,094`** (`code 1 = 0`), mapped to `IGNORE (255)` by `map_sen2cor_scl_to_shadowsense`.
- **`external_unetmobv2_v2` (Oracle Reference Only — NOT Matched-Budget):** `0.6732 / 0.6390` IoU on `509 val/test` (`CWR 99.08% / 94.72%`) and `0.6599 / 0.7171` on `2k val/test` (`CWR 98.37% / 98.31%`). Explicitly labeled non-comparable because CloudSEN12's shipped weights were pretrained on full global CloudSEN12 ROIs overlapping the splits.
- **CPU Inference Latency (`E09`, `509×509×6`, same `N=10` val patches):**
  - `B1_unet` (`1,927,972` params): `mean = 319.85 ms`, `p50 = 321.04 ms`, `p95 = 349.16 ms`, `peak_py_alloc = 0.005 MB`.
  - **`B3_hard_geometry` (`1,927,972` params, `0` additional trainable params):** **`mean = 334.30 ms` (`+14.45 ms`, `+4.5%`)**, `p50 = 334.16 ms`, `p95 = 351.04 ms`, `peak_py_alloc = 32.16 MB` ([progress_review_diagnostics.json](artifacts/cloudsen12_eval/progress_review_diagnostics.json)).
  - `B4_soft_residual` (`1,929,157` params, `+1,185` trainable params): `mean = 397.57 ms` (`+77.7 ms`, `+24.3%`), `p50 = 369.79 ms`, `p95 = 517.54 ms`, `peak_py_alloc = 11.87 MB`.

---

## 6. Statistical Validity, Failure Modes & Provenance Caveats

### 6.1 Concrete Anomalies & Failure Modes Documented in Audit Artifacts

1. **`B4_soft_residual` Near-Zero Residual Convergence:** Because `ShadowFusion`'s final layer is zero-initialized and trained on frozen `B1` features (`509×509` patches where `mean_support = 0.2130` and `exact_zero_support = 0.1798`), `w05_hybrid_soft_residual_b4_f25_s42` stopped at **`best_ep = 1`**, leaving `fusion.delta.2.weight` norm `0.010355` (`max_abs = 0.004661`). On clear-water patch `ROI_11836`, perturbations produce non-zero but minor logit shifts (`b4_vs_b1: max_dlogit=0.0521, 42 flips`; `b4_vs_rev: max_dlogit=0.0375, 94 flips`; `b4_vs_shuf: max_dlogit=0.0033, 5 flips`).
2. **Seed 44 `fixedsub` `B3` Degeneracy (Root Cause Diagnosed):** `w05_fixedsub_baseline_unet_b1_f25_s44` stopped early at **`best_ep = 2`** (vs. `ep = 10` for `orig_s42` and `fixedsub_s43`). On `ROI_11836` (`59,577` clear-water px), diffuse cloud probabilities (`p50=0.5750, p90=0.6999`, labeling `57,478` clear-water pixels as cloud) saturate `max`-projected `prior > 0.1` over `61.89%` of the patch, leaving **`0` of `30,484` shadow predictions eligible for suppression (`cand = 0`)**. This is an early-epoch calibration degeneracy, not a projection defect.
3. **`2,000×2,000` `B4` Test Collapse & Dec 26 vs. Dec 29 Reconciliation:** Only `3` of `8` validation scenes contain shadows and `0` of `6` test scenes contain clear water (`N=6`/`8`). The Dec 26 vs. Dec 29 shift in `locked_test_2000_context_oof.json` (`B5_zero_prior`: `33.43% -> 2.52%`; `B4 509`: `53.16% -> 44.34%`; `B4 2000`: `33.43% -> 1.14%`; `B6 shuffled 2000`: `52.35% -> 36.26%`) corresponds to the `982d01b` (Dec 27) rewrite of `scripts/context_experiment.py` (`+192/-86` lines); commit `6d9b5f7` (Dec 28) only added `provenance` logging (`+11/-2` lines). Both snapshots remain exploratory until unified under a single frozen replay release.
4. **Statistical Power Constraint on ROI-Cluster Bootstrap:** While `B3` clears `+0.015 to +0.060` IoU and `+37 to +71 pp` clear-water retention over `B1`, `N=10` ROIs (`509` split) and `N=15` (`15`-ROI split) rarely cross `p < 0.05` for raw shadow IoU alone; the larger `N=25` holdout reaches `p = 0.032–0.072` against `B3_shuffled_cloud`.
5. **Unverified Experimental Branches:** `B2_ssl_unet` (`ssl_checkpoint=None`, no Sentinel-2 SSL weights trained locally) and `ResNet18UNet` (`3,549,796` params) are code-verified only, not empirically benchmarked on CloudSEN12.
6. **Physical Scope Assumptions:** Single-layer horizontal shift assumes flat terrain (ignores coastal/alpine topographic DEM parallax on shadow displacement) and zenith `< 80°`.

### 6.2 Provenance Audit of `artifacts/cloudsen12_eval/` (`21` JSON Files)

- **Provenance-Verified Active Reports (`18` JSONs):**
  - Commit `6d9b5f7...` (`9` JSONs, with OOF reports nesting provenance under `real_context_study.provenance`): `budget_counts.json`, `clean_rebuild_report.json`, `context_study_2000_oof.json`, `cpu_profile.json`, `e06_100m_confirm_15rois.json`, `e06_confirm_15rois_baseline.json`, `locked_test_2000_context_oof.json`, `locked_test_509_w05.json`, `val_w05_25pct_3seeds.json`.
  - Commit `982d01b...` (`9` JSONs): `e06_height_sensitivity.json`, `external_b0_2000_val.json`, `external_b0_509_val.json`, `fresh_holdout_25rois_eval.json`, `locked_test_2000_b0.json`, `locked_test_509_b0.json`, `locked_test_509_w05_fixedsub.json`, `p1_diagnostics.json`, `val_w05_fixedsub_25pct_3seeds.json`.
- **Superseded Legacy Artifacts (`3` JSONs lacking `provenance`):** [val_summary.json](artifacts/cloudsen12_eval/val_summary.json), [context_study_2000.json](artifacts/cloudsen12_eval/context_study_2000.json), and [synthetic_context_check.json](artifacts/cloudsen12_eval/synthetic_context_check.json) remain on disk from early pre-audit sweeps and should **not** be cited in external evaluations.

---

## 7. Independent Expert Verification Commands

Experts can independently verify code integrity, water-subgroup accounting, and cold clean-directory rebuild from `e:\ShadowSense AI` (Windows PowerShell):

```powershell
# 1. Run all 6 standalone water-audit mathematical unit checks
.\.venv\Scripts\python.exe docs\shadowsense_water_audit.py

# 2. Run the full 30-test repository suite (geometry, registry, models/metrics, CloudSEN12 ingest, Phase D, E2E FastAPI)
.\.venv\Scripts\pytest.exe -v

# 3. Verify clean isolated directory rebuild against manifests & requirements.lock
.\.venv\Scripts\python.exe scripts\verify_clean_rebuild.py

# 4. Run full dataset integrity & coordinate alignment audit
.\.venv\Scripts\python.exe scripts\audit.py --manifest manifests\cloudsen12_l2a_manifest.parquet --output artifacts\cloudsen12_eval\budget_counts_recheck.json

# 5. Re-run Progress Review diagnostics (cross-manifest overlap, UNet layers, B3 latency, val-matched recall, scene-cloudiness control)
.\.venv\Scripts\python.exe scripts\run_progress_review_checks.py
```

---

## 8. Progress Review Reconciliation & Controlled Diagnostics (29 Dec 2026)

Source: [scripts/run_progress_review_checks.py](scripts/run_progress_review_checks.py) → [artifacts/cloudsen12_eval/progress_review_diagnostics.json](artifacts/cloudsen12_eval/progress_review_diagnostics.json) (addressing [docs/ShadowSense_AI_Progress_Review.pdf](docs/ShadowSense_AI_Progress_Review.pdf)).

### 8.1 Cross-Manifest Geographic & Content Disjointness (`all_disjoint = True`)

All `6/6` pairs across the `4` real Parquet manifests (`pilot_509`, `ctx_2000`, `fresh_25`, `confirm_15`) have **`roi_overlap = 0`, `acquisition_overlap = 0`, `sha256_overlap = 0`, and `geo_bbox_overlap = 0`** (footprints projected into `EPSG:4326` via `rasterio.warp.transform_bounds`). Raw imagery edge checks on both `509×509` (`ROI_00235`) and `2,000×2,000` (`ROI_12416`) show `edge zeros L=0 R=0 T=0 B=0` at exact `10.0 m` resolution.

### 8.2 Validation-Matched Recall, Support Separation & Scene-Cloudiness Control

| Split (Water ROIs / Ref Clear Water) | `mean_sup` | `zero_sup` | Seed | `B1_val_matched` IoU / Rec / CWR | `B3_hard_geo` IoU / Rec / CWR | `B3_scene_cloud` IoU / Rec / CWR | `B3_block_shuf_s42` IoU / Rec / CWR | LOO `B3 - B1m` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pilot_509_val`** (`7/10`, `658,855`) | 0.2130 | 0.1798 | 42 | 0.3029 / 0.5726 / 0.55% | 0.3627 / 0.5726 / 58.19% | **0.4071 / 0.5914 / 76.70%** | 0.3346 / 0.5852 / 31.09% | `[-0.0058, +0.0760]` |
| **`pilot_509_val`** (`7/10`, `658,855`) | 0.2130 | 0.1798 | 43 | 0.2686 / 0.5422 / 0.34% | **0.3114 / 0.5422 / 47.89%** | 0.2950 / 0.5472 / 28.48% | 0.2849 / 0.5440 / 20.11% | `[-0.0035, +0.0593]` |
| **`pilot_509_val`** (`7/10`, `658,855`) | 0.2130 | 0.1798 | 44 | 0.2877 / 0.5694 / 0.63% | 0.3459 / 0.5694 / 56.20% | **0.3804 / 0.5763 / 74.50%** | 0.3164 / 0.5769 / 27.99% | `[-0.0024, +0.0710]` |
| **`pilot_509_test`** (`3/10`, `285,438`) | 0.2631 | 0.1548 | 42 | 0.2610 / 0.6585 / 23.05% | 0.2681 / 0.6556 / **58.09%** | **0.2706** / 0.6893 / 43.02% | 0.2594 / 0.6609 / 41.10% | `[-0.0208, +0.0165]` |
| **`pilot_509_test`** (`3/10`, `285,438`) | 0.2631 | 0.1548 | 43 | 0.2311 / 0.6289 / 0.24% | **0.2356 / 0.6187 / 20.84%** | 0.2315 / 0.6341 / 0.23% | 0.2317 / 0.6250 / 7.84% | `[-0.0022, +0.0093]` |
| **`pilot_509_test`** (`3/10`, `285,438`) | 0.2631 | 0.1548 | 44 | **0.2028** / 0.6880 / 0.13% | 0.2022 / 0.6773 / **23.43%** | 0.1995 / 0.7008 / 0.11% | 0.1995 / 0.6848 / 9.17% | `[-0.0080, +0.0033]` |
| **`fresh_25_test`** (`12/25`, `2,197,111`) | 0.2415 | 0.1724 | 42 | 0.2376 / 0.6301 / 8.42% | **0.2766** / 0.5924 / 61.44% | 0.2734 / 0.6011 / **62.62%** | 0.2622 / 0.5863 / 53.87% | `[+0.0215, +0.0434]` |
| **`fresh_25_test`** (`12/25`, `2,197,111`) | 0.2415 | 0.1724 | 43 | 0.2435 / 0.6449 / 0.18% | **0.2680** / 0.6293 / **37.74%** | 0.2675 / 0.6379 / 35.89% | 0.2616 / 0.6260 / 32.87% | `[+0.0138, +0.0299]` |
| **`fresh_25_test`** (`12/25`, `2,197,111`) | 0.2415 | 0.1724 | 44 | 0.2237 / 0.6570 / 0.45% | **0.2522** / 0.6340 / 46.87% | 0.2488 / 0.6371 / **47.43%** | 0.2407 / 0.6244 / 39.05% | `[+0.0154, +0.0347]` |
| **`confirm_15_test`** (`5/15`, `608,979`) | 0.2410 | 0.1728 | 42 | 0.1919 / 0.4471 / 0.14% | 0.2177 / 0.4474 / 71.42% | **0.2270 / 0.4657 / 76.15%** | 0.2208 / 0.4558 / 72.67% | `[-0.0192, +0.0391]` |
| **`confirm_15_test`** (`5/15`, `608,979`) | 0.2410 | 0.1728 | 43 | 0.1689 / 0.3823 / 0.08% | **0.1878 / 0.3748 / 40.38%** | 0.1875 / 0.3850 / 39.29% | 0.1860 / 0.3793 / 39.01% | `[-0.0072, +0.0247]` |
| **`confirm_15_test`** (`5/15`, `608,979`) | 0.2410 | 0.1728 | 44 | 0.1844 / 0.6589 / 0.08% | 0.1991 / 0.6327 / 68.45% | **0.2054 / 0.6428 / 76.18%** | 0.1990 / 0.6402 / 69.20% | `[-0.0091, +0.0209]` |

**Key Defensible Takeaway (per Progress Review p. 6):**
In two new, strictly disjoint geographic samples (`25` and `15` ROIs), `B3_hard_geometry` (with no additional trainable parameters, `500 m` height default, `+14.45 ms` CPU overhead in initial `E09` run / `398.72 ms` in rerun) improves mean clear-water retention and shadow IoU over a validation-matched U-Net. However, **a zero-geometry `scene_cloudiness` rule (`mean_cloud_prob < 0.1`) matches or beats `B3` on `509 val` (`s42/s44`) and `15-ROI confirm` (`s42/s44`)**, and block-shuffled controls match `B3` on `15-ROI confirm`. Therefore, the strongest current empirical driver is suppressing false shadows on mostly clear scenes, while the independent benefit of precise solar alignment remains uncertain.

### 8.3 Pooled 3-Seed Shared-ROI Uncertainty, Supported-Area Isolation & Replay Root Cause

1. **Shared-Seed-Set Pooled ROI-Cluster Uncertainty (`n_bootstrap = 500`, `seeds 42–44` summed per ROI):**

| Split (`water_rois / total`) | `B3` IoU vs `B1m` (`95% CI`, `p`) | `B3` CWR (`95% CI`) | `CWR Δ` vs `B1m` (`95% CI`) | `Recall Δ` vs `B1m` (`95% CI`) | `CWR Δ` vs `B3_block_shuf` (`95% CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`pilot_509_val`** (`7/10`) | `0.3392` vs `0.2860` (`+0.0531 [-0.0123, +0.0834], p=0.460`) | `54.10% [15.90%, 54.84%]` | `+53.58 pp [-1.91, +54.73]` | `+0.0000 [-0.0171, +0.0126]` | `+27.70 pp [0.00, +28.27]` |
| **`pilot_509_test`** (`3/10`) | `0.2318` vs `0.2287` (`+0.0030 [-0.0143, +0.0150], p=0.936`) | `34.12% [2.41%, 37.20%]` | `+26.31 pp [-3.27, +28.94]` | `-0.0079 [-0.0352, +0.0154]` | `+14.75 pp [0.00, +16.19]` |
| **`fresh_25_test`** (`12/25`) | `0.2650` vs `0.2345` (`+0.0304 [-0.0058, +0.0601], p=0.148`) | `48.68% [15.40%, 64.25%]` | **`+45.67 pp [+4.82, +64.12]`** | `-0.0254 [-0.0610, +0.0016]` | `+6.75 pp [-1.63, +31.56]` |
| **`confirm_15_test`** (`5/15`) | `0.2013` vs `0.1823` (`+0.0190 [-0.0193, +0.0565], p=0.712`) | `60.08% [4.46%, 61.59%]` | **`+59.98 pp [+1.20, +61.58]`** | `-0.0112 [-0.0562, +0.0176]` | `-0.21 pp [-0.24, +1.50]` |

2. **Supported-Area-Only (`support > 0`, `s42`) Isolation:** Inside pixels where geometry is active (`support > 0`), `B3_hard_geometry` CWR reaches **`71.63%`** (`509 val`), **`70.01%`** (`509 test`), **`71.37%`** (`fresh 25`), and **`91.80%`** (`confirm 15`) vs. `B1_val_matched` (`0.58%`, `27.49%`, `8.25%`, `0.07%`) and `B3_block_shuffle_s42` (`38.23%`, `49.41%`, `62.47%`, `93.40%`).
3. **Exact Wide-Context Replay Divergence (`git diff 0901c7e 982d01b`):** The Dec 26 vs. Dec 29 change in `locked_test_2000_context_oof.json` (`B5_zero_prior`: `33.43% -> 2.52%`; `B4 2000`: `33.43% -> 1.14%`) occurred at the exact stage in `scripts/context_experiment.py` where `982d01b` switched `_fit_fusion_state` checkpoint selection from `eval_items` (`test`-leaked selection) to `val_items` (`selection_split="val"`), exposing `B4`'s OOD calibration collapse while `B1_unet` (`33.41%`) remained invariant.
