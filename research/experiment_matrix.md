# Experiment Matrix (E01–E09) and Verification Protocol (§9, §9.1)

## Acceptance Criteria (Frozen Before Locked Test Evaluation)

- **Primary endpoint:** Shadow IoU at 25% labelled training ROI groups, comparing `B4_soft_residual` against matched `B1_unet` (and `B5_zero_prior` parameter control).
- **Provisional engineering target:** +3.0 absolute shadow IoU points at 25% labels with no more than 2.0 points of recall reduction, supported by paired ROI-cluster bootstrap confidence intervals across >= 3 seeds.
- **Statistical rule:** Aggregate pixel counts across the evaluation set and bootstrap by `roi_id` (paired), never treating adjacent pixels as independent samples.

## Experiment Matrix

| ID | Experiment | Variants / Factors | Evidence Recorded |
| :--- | :--- | :--- | :--- |
| `E01` | Dataset audit + reference baseline | `scripts/audit.py`, `B1_unet` | Manifest SHA-256, ROI split integrity, reproducible validation metrics |
| `E02` | Supervised vs. SSL at 25% | `B1_unet` vs `B2_ssl_unet` (only with compatible weights) | **Deferred under §7.3 Checkpoint Gate** (no verified 6-band L2A MoCo/DeepCluster weights; ImageNet rejected) |
| `E03` | Hard vs. soft vs. zero prior | `B3_hard_geometry`, `B4_soft_residual`, `B5_zero_prior` | Geometric prior contribution & parameter-count control |
| `E04` | Label budgets learning curve | 10%, 25%, 50%, 100% nested ROI subsets | Nested learning curve across >= 3 seeds |
| `E05` | Water / dark surfaces | Independent water occurrence subset | Water false-positive rate |
| `E06` | Height range sensitivity | Sweep `heights_m` bounds on validation | Robustness to unknown cloud height |
| `E07` | Wrong azimuth & missing metadata | `B6_wrong_azimuth` & missing solar angles | Negative control & exact spectral fallback |
| `E08` | Held-out regions and borders | Regional holdout + off-patch border subsets | Generalisation and partial-context recall |
| `E09` | CPU inference profiling | Latency & memory for `B1` vs `B4` | Engineering efficiency cost |
