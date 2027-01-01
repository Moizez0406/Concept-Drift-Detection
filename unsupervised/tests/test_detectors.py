"""Controlled checks for detector response and evaluation bookkeeping."""

from __future__ import annotations

import unittest

import numpy as np

from unsupervised.detectors import DetectorConfig, run_adwin, run_ks, run_page_hinkley
from unsupervised.evaluation import evaluate_alarms, group_alarm_events, operational_onset


class DetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.vstack((np.full((1000, 2), 3.0), np.full((1000, 2), 7.0)))
        self.config = DetectorConfig(
            ks_reference_window=200,
            ks_current_window=100,
            ks_step=100,
            ks_family_alpha=0.05,
        )

    def test_all_detectors_alarm_on_controlled_mean_shift(self) -> None:
        self.assertTrue(any(index >= 1000 for index in run_adwin(self.X, self.config)))
        self.assertTrue(any(index >= 1000 for index in run_page_hinkley(self.X, self.config)))
        self.assertTrue(any(index >= 1000 for index in run_ks(self.X, self.config)))

    def test_no_detector_alarms_on_constant_stationary_stream(self) -> None:
        stationary = np.full((1000, 2), 3.0)
        self.assertEqual(run_adwin(stationary, self.config), [])
        self.assertEqual(run_page_hinkley(stationary, self.config), [])
        self.assertEqual(run_ks(stationary, self.config), [])

    def test_ks_rejects_overlapping_window_configuration(self) -> None:
        config = DetectorConfig(ks_reference_window=100, ks_current_window=100, ks_step=50)
        with self.assertRaises(ValueError):
            run_ks(self.X, config)


class EvaluationTests(unittest.TestCase):
    def test_alarm_grouping_uses_cooldown(self) -> None:
        self.assertEqual(group_alarm_events([100, 101, 200, 451, 452], cooldown=250), [100, 451])

    def test_metrics_separate_false_alarm_and_detection(self) -> None:
        result = evaluate_alarms(
            [300, 650, 1100, 1200], onset=1000, warmup=250, cooldown=250,
            horizon=500, stable_end=500,
        )
        self.assertEqual(result.false_alarm_events, 1)
        self.assertEqual(result.pre_onset_transition_alarm_events, 1)
        self.assertEqual(result.alarm_time, 1100)
        self.assertEqual(result.detection_delay, 100)
        self.assertFalse(result.missed)

    def test_smooth_drift_onset_uses_probability_threshold(self) -> None:
        p = np.array([0.0, 0.03, 0.12, 0.5])
        self.assertEqual(operational_onset("gradual", 1, p, 0.1), 2)


if __name__ == "__main__":
    unittest.main()
