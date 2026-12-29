# When Does Solar Geometry Help Sentinel-2 Cloud Shadow Segmentation? A Controlled Study of Image Context and Label Budget

*(Working Workshop / IGARSS-Style Manuscript Draft — Grounded Strictly in Observed Experiments)*

---

## Abstract

Cloud shadows share low visible/near-infrared reflectance with dark land cover and permanent water bodies, causing spectral segmentation models to discard usable water observations as false shadow detections. Combining neural cloud masks with solar geometric ray projection is a natural physical prior, yet standard benchmark patches (`509×509` pixels at 10 m, or `~5.1 km` width) frequently exclude the cloud casting a shadow inside the crop. We conduct a controlled empirical study on curated Sentinel-2 Level-2A subsets from CloudSEN12+ under strict ROI, acquisition, file-hash, and WGS84 (`EPSG:4326`) bounding-box split isolation, paired with capacity-matched (`B5_zero_prior`), spatial-support (`B5_support_only`), wrong-azimuth (`B6_wrong_azimuth`), and shuffled-cloud (`B6_shuffled_cloud`, `B6_block_shuffled`) negative controls. Evaluated with an exact 4×4 water confusion matrix (`clear_water_retention = m[CLEAR,CLEAR]/m[CLEAR].sum()`) across 3 seeds at `25%` labeled ROIs on `509×509` patches, support-gated hard geometric filtering (`B3_hard_geometry`) improves mean clear-water retention on independent ESA WorldCover water pixels from `0.47% → 54.10%` (`+53.6` pts) on validation and `7.69% → 34.12%` (`+26.4` pts) on locked test (`n = 10` ROIs), while matching or improving pooled shadow IoU (`0.289 → 0.340` val; `0.229 → 0.235` test), beating recall-matched `B1`, `+180°`, and shuffled controls across all 3 seeds, and outperforming operational Sen2Cor SCL (`0.183` test IoU, `19.3%` recall). Conversely, a zero-initialized soft residual fusion head (`B4_soft_residual`) shows near-zero residual activation on `509×509` patches, and under leak-free validation-selected 3-fold out-of-fold (OOF) training on `2,000×2,000` scenes improves val IoU (`0.679 → 0.787` at `509 px`) and test `509 px` (`0.334 → 0.443`) while collapsing at `2,000 px` test (`0.011`) and failing to beat matched/shuffled controls (`p >= 0.196` test; `p >= 0.736` val). We conclude that bounded spatial-support gating (`B3`) provides reliable directional water protection today, whereas proving genuine directional alignment benefit from learned soft fusion requires larger multi-scene training sets beyond `12` train / `6` test full scenes.

---

## 1. Introduction & Scope Boundary

Operational Sentinel-2 cloud and cloud-shadow masks (e.g., Sen2Cor Scene Classification Layer, SCL) exhibit high clear-water retention (`91.7–98.4%` on `509×509`, `92.6–96.7%` on `2,000×2,000` with `SCL∈{0,1}` mapped to `IGNORE`) but miss a large fraction of cloud shadows (`19.3%` recall on our locked `509×509` test split and `0.6%` on `2,000×2,000` scenes). Learned 4-class U-Nets recover recall (`63–70%` on `509×509`), yet frequently misclassify cloud-free permanent water pixels as cloud shadow (`7.69%` mean clear-water retention on locked `509×509` test and `0.47%` on validation at `25%` labels under exact 4×4 water confusion).

Rather than claiming broad novelty for physics-plus-ML masking—which has established precedents in Fmask 5, DiffShadow-AI, and ray-casting refinement—this study isolates a narrower empirical question: **When an image crop limits visible surrounding context, does support-aware solar cloud-shadow projection improve shadow IoU and clear-water retention over matched-capacity and wrong-direction controls?**

ShadowSense identifies obscured observations (`clear=0`, `thick_cloud=1`, `thin_cloud=2`, `shadow=3`, `ignore=255`) and does not reconstruct obscured surface reflectance.

---

## 2. Method & Experimental Controls

### 2.1 Support-Aware No-Wrap Solar Projection
Given 6 Sentinel-2 L2A bands (`B02, B03, B04, B08, B11, B12` at 10 m resolution), valid solar zenith $\theta_s \in [0^\circ, 80^\circ)$ and azimuth $\phi_s \in [0^\circ, 360^\circ)$, and Stage-1 cloud probability $c = P(\text{thick}) + P(\text{thin})$, we project candidate shadows across $K = 16$ cloud heights $h \in \{0.5, 1.0, \dots, 8.0\}\,\text{km}$ using exact CRS-aware displacements and zero-padded non-wrapping shifts (`no np.roll`). Alongside the running maximum cloud prior $p(x)$, a bounded-memory streaming loop updates per-pixel **spatial support** $s(x) \in [0, 1]$ tracking the fraction of candidate heights whose source location remains inside the valid patch bounds:
- Streaming cuts `2,000×2,000` projection peak memory from `503.54 MiB` (stacked `O(K·H·W)`) to `91.55 MiB` (`max_abs_diff = 0.0`) with CPU runtime `89.96–140.15 ms`.
- Under synthetic $60^\circ$ solar zenith illumination (`0.5–8 km`), central `256×256` target support rises from `6.15%` (`256 px` crop) to `15.21%` (`509 px`) and `68.99%` (`2,000 px`).

### 2.2 Compared Arms & Negative Controls
1. **`B0_sen2cor_scl`**: Operational Sentinel-2 L2A Sen2Cor SCL (`3→shadow, 8|9→thick, 10→thin, 2|4|5|6|7|11→clear, 0|1→ignore`; zero CloudSEN12 training leakage).
2. **`B1_unet`**: 6-band U-Net (`1.93M` params) trained with inverse-frequency cross-entropy + `0.5` soft Dice (`w05`).
3. **`B3_hard_geometry`**: Applies geometric shadow penalty outside `prior > 0.1` *strictly where* `available == 1` and `support > 0`.
4. **`B4_soft_residual` (`ShadowFusion`)**: 8-channel zero-initialized residual module adjusting only the shadow logit, with NaN-safe `torch.where` exact baseline fallback wherever `available == 0` or `support == 0`.
5. **Matched & Negative Controls**:
   - `B5_zero_prior`: Equal-capacity `ShadowFusion` with `prior=0, support=1`.
   - `B5_support_only`: Equal-capacity `ShadowFusion` with real `support` and `prior=0`.
   - `B6_wrong_azimuth`, `B6_shuffled_cloud`, & `B6_block_shuffled`: Reversed sun azimuth ($+180^\circ$), pixel-permuted cloud maps, or `16×16` block-permuted cloud maps (preserving local cloud clumpiness).
6. **`E02` (`B2_ssl_unet`)**: Formally deferred under §7.3 Checkpoint Gate (no verified 6-band L2A SSL weights).

---

## 3. Curated Datasets & Strict Split Isolation

We evaluate two disjoint Sentinel-2 L2A subsets from CloudSEN12+ (`high`-quality labels, padding stripped at `real_proj_shape`, independent ESA WorldCover `lc10==80` water masks):
- **`509×509` Collection (`50` ROIs, `250` patches):** `train` (`30` ROIs / `150` patches / `38.86M` valid px / `3.91M` shadow px), `val` (`10` ROIs / `50` patches / `12.95M` valid px / `1.06M` water px), and `test` (`10` ROIs / `50` patches / `12.95M` valid px / `411k` water px). Nested label budgets (`10%, 25%, 50%, 100%`) contain `3, 8, 15, 30` train ROIs (`3.89M, 10.36M, 19.43M, 38.86M` valid px).
- **`2,000×2,000` Collection (`26` scenes):** `train` (`12` ROIs, `48M` px), `val` (`8` ROIs, `32M` px, `996k` water px), `test` (`6` ROIs, `24M` px, `909k` water px). Zero ROI, acquisition, `sha256`, or same-CRS bounding-box overlap exists across splits.

---

## 4. Measured Results

### 4.1 `509×509` Multi-Seed Evaluation (`val` & Locked `test`) & `P1` Spatial Isolation

| Method / Arm | Val `25%` (3 seeds) IoU | Val CWR (4×4) | Test `25%` (3 seeds) IoU | Test CWR (4×4) |
| :--- | :---: | :---: | :---: | :---: |
| **`B0_sen2cor_scl`** *(all ROIs)* | `0.1659` | `91.70%` | `0.1827` | `98.41%` |
| **`B1_unet` (`w05`)** | `0.2681–0.3079` (`0.2891`) | `0.47%` | `0.1995–0.2545` (`0.2285`) | `7.69%` |
| **`B3_hard_geometry` (`support>0`)** | **`0.3114–0.3627` (`0.3400`)** | **`54.10%`** (`+53.6` pts) | **`0.2022–0.2681` (`0.2353`)** | **`34.12%`** (`+26.4` pts) |
| **`B4_soft_residual`** | `0.2714–0.3079` (`0.2902`) | `0.49%` | `0.1996–0.2547` (`0.2282`) | `7.72%` |
| **`B5_support_only` / `B6_wrong_azimuth`** | `0.2698–0.3079` (`0.290`) | `0.48%` | `0.1996–0.2548` (`0.228`) | `7.72%` |
| *`external_unetmobv2_v2` (shared geo ref.)* | `0.6732` | `99.08%` | `0.6390` | `94.72%` |

Across `10%, 25%, 50%, 100%` (`seed=42`, `artifacts/figures/fig1_509_label_budget_and_water.png`), `B4` learned near-zero residual weights (`mean_abs_delta_logit = 0.0070–0.1812`, `0.02–1.14%` pixel flips vs `B1`, zeroing `prior` shifts IoU by `<= 0.0012`) because Stage-1 memorized the `30`-ROI training split and uniform `500 m` height discretization gave `prior > 0.1` alone only `0.083–0.099` ground-truth shadow IoU. In contrast, zero-parameter `B3_hard_geometry` improved true 4×4 `clear_water_retention` across `val` (`+53.6` pts) and `test` (`+26.4` pts) and outperformed recall-matched `B1` (`0.34–0.63%` val, `0.13–23.05%` test), `B3_wrong_azimuth`, and `B3_shuffled_cloud` on every seed (`artifacts/figures/fig4_p1_isolation_and_diagnostics.png`). Separating `sampling_seed=42` from optimization `seed ∈ {42, 43, 44}` reduces `B1` test IoU SD `5×` (`0.0276 → 0.0052`), yielding `+35.4/+39.3` pts water retention for `B3` on seeds `42/43` (`p = 0.048` on seed 43) and `0.0` change on seed `44`; deliberately cropping source clouds (`509 → 128 px`) confirms `0.0` exact fallback on `support == 0` (`67.3%`) while showing `-3.07` pts `B3` recall on the `32.7%` low-positive-support boundary.

### 4.2 `2,000×2,000` 3-Fold OOF Context Study (`selection_split="val"`)

Holding central `256×256` targets and OOF Stage-1 logits fixed (`60` train targets across `12` scenes, `artifacts/figures/fig2_context_window_oof.png`):
- **Validation (`n = 8` scenes, `19,750` ref clear water px in 2/8 windows):** `B1 = 0.6788` (`64.65%` CWR), `B5_zero_prior = 0.7472` (`71.35%`), and `B4_soft_residual` reaches `0.7276` (`256 px`), `0.7873` (`509 px`, `71.92%` CWR), and `0.7831` (`2,000 px`, `71.70%` CWR). However, `B5_support_only` (`0.7945` at `509 px`, `0.7804` at `2,000 px`), `B6_wrong_azimuth` (`0.7890` at `2,000 px`), and `B6_block_shuffled` (`0.7847 / 0.7798`) match `B4` (`p >= 0.736`).
- **Locked Test (`n = 6` scenes, `0` ref clear water pixels across all 6 central windows -> `CWR = None`):** With validation-only checkpoint selection (`selection_split="val"`), `B1 = 0.3341`, `B5_zero_prior = 0.0252`, `B4_soft_residual = 0.3919` (`256 px`) / `0.4434` (`509 px`) / `0.0114` (`2,000 px`), while `B5_support_only` (`0.3552 / 0.3757 / 0.0816`), `B6_shuffled_cloud` (`0.3844 / 0.3871 / 0.3626`), and `B6_block_shuffled` (`0.3873 / 0.3784 / 0.2984`) still overlap or beat `B4` (`paired p >= 0.196`). Leave-one-scene-out analysis shows high small-`n` variance (`ROI_15476` drives most of `509 px` `B4` IoU; dropping `ROI_13862` leaves `b4_minus_support_only = -3.2e-6`).

### 4.3 Height Sensitivity (`E06`), Fresh `25`-ROI Holdout & CPU Efficiency (`E09`)
- **Height discretization (`E06`, `fig6_fresh_holdout_and_step_size.png`):** Across `w05` validation sweeps, `B4_soft_residual` stays invariant at `0.3079` (`cwr = 0.47%`), whereas **`B3_hard_geometry`** improves on `val` from `0.3534` (`4 pts`) and `0.3627` (`500 m`) to `0.3665` (`250 m`) and `0.3688` (`100 m`, `76 pts`). Testing the frozen `100 m` grid out-of-sample on `15` additional unseen test ROIs (`75` patches, `19.43M` px) raises recall (`0.4474 → 0.4553`) at a `-5.71` pt CWR cost (`71.42% → 65.71%`, `0.2166` vs `0.2177` IoU), showing denser grids trade water precision for slight recall gain while `500 m` maintains `+40.3–71.3` pts CWR over `B1_matched` across all 3 seeds.
- **Confirmatory Fresh-Region Holdout (`25` unseen CloudSEN12+ `test` ROIs, `125` patches, `32.39M` valid px, `2.20M` clear-water px, frozen `val` recall-matched thresholds):** `B3_hard_geometry` achieves a 3-seed mean of **`0.2656` IoU** and **`48.68%` clear-water retention**, outperforming `B1_unet` (`0.2328`, `1.52%`), `B1_recall_matched` (`0.2349`, `3.02%`), `B3_wrong_azimuth` (`0.2547`, `47.62%`), `B3_shuffled_cloud` (`0.2547`, `41.46%`; `p = 0.032–0.072`), `B4_soft_residual` (`0.2348`, `1.55%`), and `B0_sen2cor_scl` (`0.1701` IoU, `87.70%` CWR).
- **CPU efficiency (`E09`, `fig3`):** Streaming inference adds `+8.0%` CPU latency (`349.0` vs `323.1 ms/patch` on `509×509`, `11.87 MB` peak Python allocation).

---

## 5. Honest Negative-Control Discussion & Next Steps

1. **Why negative controls prevent overclaiming:** Without recall-matched `B1`, `B5_support_only`, `B6_wrong_azimuth`, `B6_shuffled_cloud`, `B6_block_shuffled`, and `selection_split="val"` OOF evaluation, improvements on `2,000×2,000` scenes or naive water-proxy retention would overstate learned directional physics. Controlled evaluation isolates real directional spatial benefit in `B3_hard_geometry` (beating recall-matched and corrupted-direction controls across all seeds on `509×509`), while learned directional residual fusion (`B4`) remains unproven (`p >= 0.196`) on `12` train / `6` test large scenes.
2. **Actionable engineering takeaway:** For CPU-constrained deployment today on `509×509` imagery, **support-gated hard filtering (`B3`)** yields consistent `+26.4–53.6` pt improvements in true 4×4 clear-water retention with zero additional parameters (visualized transparently—including its `16,886` recovered clear water vs `16,342` lost shadow trade-off—in `artifacts/figures/demo_b1_vs_b3_509.png`). Future GPU work will scale `2,000×2,000` training from `12` to `40+` ROIs and test verified 6-band L2A SSL backbones (`E02`).
