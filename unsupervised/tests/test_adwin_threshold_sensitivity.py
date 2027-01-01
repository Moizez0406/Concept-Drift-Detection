"""Checks for the threshold handling used by the ADWIN sensitivity sweep."""

from __future__ import annotations

import unittest

import numpy as np

from unsupervised.adwin_threshold_sensitivity import (
    resolve_thresholds,
    run_adwin_with_thresholds,
)
from unsupervised.detectors import DetectorConfig, run_adwin


class ThresholdSensitivityTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(3)
        self.X = rng.normal(3.0, 1.0, size=(2000, 2))
        self.X[1000:] += 4.0
        self.config = DetectorConfig()

    def test_fixed_five_reproduces_benchmark_adwin(self) -> None:
        thresholds = resolve_thresholds(self.X, "fixed_5", warmup=500)
        expected = run_adwin(self.X, self.config)
        self.assertTrue(expected)
        self.assertEqual(run_adwin_with_thresholds(self.X, thresholds, self.config), expected)

    def test_benchmark_median_rule_matches_sweep_median_rule(self) -> None:
        calibrated = DetectorConfig(adwin_calibration_samples=500)
        thresholds = resolve_thresholds(self.X, "warmup_median", warmup=500)
        self.assertEqual(
            run_adwin(self.X, calibrated),
            run_adwin_with_thresholds(self.X, thresholds, self.config),
        )

    def test_sweep_overrides_a_calibrated_base_config(self) -> None:
        calibrated = DetectorConfig(adwin_calibration_samples=500)
        thresholds = resolve_thresholds(self.X, "fixed_5", warmup=500)
        self.assertEqual(
            run_adwin_with_thresholds(self.X, thresholds, calibrated),
            run_adwin(self.X, self.config),
        )

    def test_calibration_longer_than_stream_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_adwin(self.X[:100], DetectorConfig(adwin_calibration_samples=500))

    def test_calibration_ignores_samples_after_warmup(self) -> None:
        changed = self.X.copy()
        changed[500:] += 100.0
        np.testing.assert_array_equal(
            resolve_thresholds(self.X, "warmup_median", warmup=500),
            resolve_thresholds(changed, "warmup_median", warmup=500),
        )

    def test_calibrated_threshold_is_estimated_per_feature(self) -> None:
        shifted = self.X + np.array([0.0, 10.0])
        thresholds = resolve_thresholds(shifted, "warmup_median", warmup=500)
        self.assertAlmostEqual(thresholds[1] - thresholds[0], 10.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
