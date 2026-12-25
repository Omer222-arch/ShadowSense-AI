# Literature Matrix, 15-Source Screen, and Novelty Gate (§3, Review p.5 & p.8)

| # | Source / Short Title | Role | Key Observation & Implication for ShadowSense |
| :--- | :--- | :--- | :--- |
| 01 | **Gbodjo et al. (2026)**, *RSE* 334, 115205 | Self-supervised learning | §§3.3 and 6.1 use 13 Level-1C bands on CloudSEN12 and note SSL (MoCo/DeepCluster) is weaker for cloud shadows than clouds, suggesting physical shadow reasoning. |
| 02 | **NASA IMPACT Fmask 5** | Hybrid reference | Combines learned cloud detection with geometric shadow reasoning (`B0`). Record exact method variant, input product, and output class mapping; do not claim first-ever physics+ML hybrid. |
| 03 | **DiffShadow-AI** | Geometry & learning | Integrates differentiable projection and cloud height estimation on VIIRS. Close precedent on a different sensor and task. |
| 04 | **Ray casting with probability refinement** | Sentinel-2 geometry | Searches cloud heights and refines projected shadow candidates. Compare how uncertainty (`max` vs `weighted` vs support) is represented. |
| 05 | **TIP method** | Projection geometry | Uses viewing and solar angles. Quantifies the cost of ignoring sensor viewing direction / parallax. |
| 06 | **Aybar et al. (2022) — CloudSEN12** | Original benchmark | Global 509×509 dense labels (`clear`, `thick`, `thin`, `shadow`), solar angles, and ROI metadata. Keep original benchmark replication separate from later releases. |
| 07 | **Aybar et al. (2024) — CloudSEN12+** | Context experiment | Adds curated labels and 2,000×2,000 scenes (`real_proj_shape=2000`) suitable for testing source-context availability (`256` vs `509` vs `2,000`). |
| 08 | **TACO release card (`tacofoundation/cloudsen12`)** | Data contract | Documents bottom/right zero padding (`509→512`, `2000→2048`), `real_proj_shape`, `s2_mean_solar_azimuth_angle` / `s2_mean_solar_zenith_angle`, and ROI ID updates. |
| 09 | **CloudS2Mask (2024)** | Learned reference | Sentinel-2 neural segmentation comparator. Audit for shared training geography before interpreting performance. |
| 10 | **Global Swin-Unet** | Learned reference | Global Sentinel-2 cloud and shadow model. Consider only after fair controlled U-Net baselines. |
| 11 | **HLS Swin-Unet** | Product transfer | Surface-reflectance model for harmonized Landsat/Sentinel-2 data; product processing affects comparisons with Level-2A. |
| 12 | **Colombia mining study** | Regional application | Examines Sentinel-2 cloud-shadow geometry in practical regional mapping; stratify difficult terrain separately. |
| 13 | **MSCloudCAM** | Preprint | Multi-scale context and attention for four classes; compares spatial context against explicit physics. |
| 14 | **s2cloudless workflow** | Rule-based comparator | Earth Engine community workflow combining projected clouds and dark pixels. |
| 15 | **ESA WorldCover (`lc10` v100)** | Evaluation reference | Defines independent permanent water (`class 80`) subgroup for false-positive / clear-water retention evaluation (never used as a shadow label). |

## Replication vs. Adapted Experiment Declaration

- **Gbodjo et al. (2026) source study** trained MoCo/DeepCluster on **13 Sentinel-2 Level-1C bands** and reported balanced accuracy.
- **ShadowSense** adapts the problem to **6 Sentinel-2 Level-2A bands** (`B02, B03, B04, B08, B11, B12`) aligned to 10 m and evaluates **pooled shadow IoU, recall, precision, and clear-water retention** under ROI-cluster bootstrap. Numerical scores are therefore not directly equated to published Level-1C balanced accuracy.

## Research Questions

- **RQ1 (Context & Support):** At 25% labeled training ROIs, does correctly oriented, support-aware cloud projection (`B4`) improve shadow IoU over both a capacity-matched zero-prior control (`B5`) and a spatial-support-only control (`B5_support_only`)?
- **RQ2 (Water & Dark Surfaces):** Does the improvement persist in permanent water scenes (`E05`, measured via clear-water retention and water FP rate) and held-out ROIs (`E08`)?
- **RQ3 (Incomplete Context & Fallback):** Does support-aware soft residual fusion (`B4`) preserve recall better than hard geometric filtering (`B3`) when source clouds lie outside the patch (`support == 0`) or solar metadata are missing?
