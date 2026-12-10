# Literature Matrix and Novelty Gate (§3)

| Source | Key Observation | Design Consequence in ShadowSense |
| :--- | :--- | :--- |
| Gbodojo et al. (2026), §6.1 | Self-supervised representation learning (MoCo/DeepCluster) is weaker for cloud shadows than clouds; authors suggest physical projection. | Compare learned spectral/SSL baselines (`B1`, `B2`) directly against physics-guided residual fusion (`B4`). |
| Aybar et al. (2022) — CloudSEN12 | Global Sentinel-2 dense labels (`clear`, `thick cloud`, `thin cloud`, `shadow`), solar angles, and ROI metadata. | Audit dataset release mapping; enforce strict `roi_id` split separation and checksum registry. |
| NASA IMPACT Fmask 5 | Combines learned cloud detection with geometric shadow reasoning (`B0` reference). | Strong competing hybrid baseline; do not claim first-ever physics+ML hybrid. |
| CloudS2Mask (2024) | Deep learning cloud and cloud shadow segmentation baseline. | Include as external comparison target where compatible. |
| CloudSEN12 metadata docs | Documents solar zenith, azimuth fields, CRS, and units. | Validate units, north-up/affine orientation, and missing-angle fallback before computing priors. |

## Research Questions

- **RQ1:** Does a soft geometric prior (`B4`) improve shadow IoU at 25% labelled training ROIs against a matched spectral-only model (`B1`)?
- **RQ2:** Does the improvement persist in dark-water scenes (`E05`) and held-out ROIs (`E08`)?
- **RQ3:** Does a soft residual prior (`B4`) preserve recall better than hard geometric filtering (`B3`) when solar metadata or off-patch cloud context are incomplete?
