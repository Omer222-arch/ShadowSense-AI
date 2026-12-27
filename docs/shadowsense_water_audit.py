"""Audit aligned ShadowSense predictions, using NumPy. Run directly for self-tests.

Use water_counts(truth, prediction, water, water_value=80) for raw WorldCover
or water_value=1 for the project's binary water mask. Supply 2-D arrays with
matching footprints and transforms. Verify spatial alignment before use.
Pass the same boolean valid_mask to each model. No-data target code is 255.
Sum 4 x 4 matrices over patches within each ROI before calculating rates.
Keep different seeds separate. Output rates are fractions, or None if undefined.
"""
import numpy as np

CLEAR, SHADOW, IGNORE = 0, 3, 255


def water_counts(truth, prediction, water, *, water_value, valid_mask=None):
    """Rows are reference classes and columns are predicted classes."""
    truth, prediction, water = map(np.asarray, (truth, prediction, water))
    if truth.ndim != 2 or truth.shape != prediction.shape or truth.shape != water.shape:
        raise ValueError("Expected aligned 2-D arrays of the same shape")
    if water_value not in (1, 80):
        raise ValueError("Choose 1 for binary water or 80 for raw WorldCover")
    valid = np.ones(truth.shape, bool) if valid_mask is None else np.asarray(valid_mask)
    if valid.dtype != np.bool_ or valid.shape != truth.shape:
        raise ValueError("valid_mask must be an aligned boolean array")
    if not np.isin(truth[valid], (0, 1, 2, 3, IGNORE)).all():
        raise ValueError("Unexpected label. Convert nodata labels to 255 before scoring.")
    valid = valid & (truth != IGNORE)
    if not np.isin(prediction[valid], (0, 1, 2, 3)).all():
        raise ValueError("Invalid prediction on a valid reference pixel")
    if water_value == 1 and not np.isin(water[valid], (0, 1, IGNORE)).all():
        raise ValueError("Expected binary water codes 0, 1, 255")
    if water_value == 80 and np.any(water[valid] == 1):
        raise ValueError("Check whether the water mask is binary")
    selected = valid & (water == water_value)
    indices = 4 * truth[selected].astype(np.int64) + prediction[selected].astype(np.int64)
    return np.bincount(indices, minlength=16).reshape(4, 4)


def water_report(counts):
    """Compute pooled rates from counts. Do not average per-patch percentages."""
    m = np.asarray(counts)
    if m.shape != (4, 4) or m.dtype.kind not in 'ui' or (m < 0).any():
        raise ValueError("Expected a 4 x 4 nonnegative integer confusion matrix")
    total = int(m.sum())
    clear = int(m[CLEAR].sum())
    negative = total - int(m[SHADOW].sum())
    false_shadow = int(m[:, SHADOW].sum()) - int(m[SHADOW, SHADOW])

    def rate(n, d):
        return int(n) / d if d else None

    return {
        "valid_water": total, "reference_clear_water": clear,
        "reference_nonshadow_water": negative, "false_shadow_on_water": false_shadow,
        "clear_water_retention": rate(m[CLEAR, CLEAR], clear),
        "clear_water_lost_to_shadow": rate(m[CLEAR, SHADOW], clear),
        "clear_water_lost_to_cloud": rate(m[CLEAR, 1] + m[CLEAR, 2], clear),
        "shadow_false_positive_rate_on_water": rate(false_shadow, negative),
        "dossier_proxy_for_comparison": rate(total - false_shadow, total),
    }


if __name__ == "__main__":
    import unittest

    class TestWaterAudit(unittest.TestCase):
        def test_cloud_losses(self):
            ref = np.zeros((1, 100), dtype=int)
            pred = np.array([[0] * 60 + [1] * 30 + [3] * 10])
            r = water_report(water_counts(ref, pred, ref + 80, water_value=80))
            self.assertEqual(r["clear_water_retention"], 0.6)
            self.assertEqual(r["dossier_proxy_for_comparison"], 0.9)
            self.assertEqual(r["clear_water_lost_to_shadow"], 0.1)

        def test_all_cloud(self):
            r = water_report(water_counts([[0]], [[2]], [[1]], water_value=1))
            self.assertEqual(r["clear_water_retention"], 0)
            self.assertEqual(r["dossier_proxy_for_comparison"], 1)

        def test_true_shadow_and_ignore(self):
            m = water_counts([[0, 3, 255, 2]], [[3, 3, 255, 0]],
                             [[1, 1, 1, 1]], water_value=1)
            self.assertEqual(water_report(m)["shadow_false_positive_rate_on_water"], 0.5)
            self.assertEqual(water_report(m)["valid_water"], 3)

        def test_undefined(self):
            r = water_report(water_counts([[0]], [[0]], [[0]], water_value=1))
            self.assertIsNone(r["clear_water_retention"])
            self.assertIsNone(r["shadow_false_positive_rate_on_water"])

        def test_invalid_predictions(self):
            with self.assertRaises(ValueError):
                water_counts([[0]], [[255]], [[1]], water_value=1)

        def test_shared_mask_and_pooling(self):
            m = water_counts([[0, 0]], [[0, 255]], [[1, 1]],
                             valid_mask=[[True, False]], water_value=1)
            self.assertEqual(water_report(m + m)["reference_clear_water"], 2)

    unittest.main()
