"""Explicit unsupervised detectors operating only on observed X values."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from river.drift import ADWIN, PageHinkley
from scipy.stats import ks_2samp


@dataclass(frozen=True)
class DetectorConfig:
    adwin_delta: float = 0.002
    adwin_binary_threshold: float = 5.0
    # When set, replaces the fixed threshold with the per-feature median of the
    # first ``adwin_calibration_samples`` observations.
    adwin_calibration_samples: int | None = None
    ph_min_instances: int = 30
    ph_delta: float = 0.005
    ph_threshold: float = 200.0
    ph_alpha: float = 0.9999
    ph_mode: str = "both"
    ks_reference_window: int = 500
    ks_current_window: int = 200
    ks_step: int = 200
    ks_family_alpha: float = 0.05


def _validate_X(X: np.ndarray) -> np.ndarray:
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("X must have shape (n_samples, 2)")
    if not np.isfinite(values).all():
        raise ValueError("X must contain only finite observations")
    return values


def adwin_thresholds(values: np.ndarray, config: DetectorConfig) -> np.ndarray:
    """Return the binarization threshold of each feature, using only ``X``."""
    samples = config.adwin_calibration_samples
    if samples is None:
        return np.full(values.shape[1], config.adwin_binary_threshold)
    if not 0 < samples <= len(values):
        raise ValueError("ADWIN calibration needs 0 < samples <= len(X)")
    return np.median(values[:samples], axis=0)


def run_adwin(X: np.ndarray, config: DetectorConfig) -> list[int]:
    """Monitor two bounded Bernoulli indicators, combining feature alarms by OR.

    With calibration, the first samples are buffered to fix the thresholds and
    then replayed, so an alarm inside that buffer would only be available once
    it is full. The benchmark excludes that warm-up from scoring.
    """
    values = _validate_X(X)
    thresholds = adwin_thresholds(values, config)
    detectors = [ADWIN(delta=config.adwin_delta) for _ in range(2)]
    alarm_indices: list[int] = []
    for index, row in enumerate(values):
        for feature, value in enumerate(row):
            # The Gaussian features themselves are unbounded; this indicator is in [0, 1].
            detectors[feature].update(float(value > thresholds[feature]))
            if detectors[feature].drift_detected:
                alarm_indices.append(index)
    return sorted(set(alarm_indices))


def run_page_hinkley(X: np.ndarray, config: DetectorConfig) -> list[int]:
    """Monitor each raw feature mean with an independent Page-Hinkley instance."""
    values = _validate_X(X)
    detectors = [
        PageHinkley(
            min_instances=config.ph_min_instances,
            delta=config.ph_delta,
            threshold=config.ph_threshold,
            alpha=config.ph_alpha,
            mode=config.ph_mode,
        )
        for _ in range(2)
    ]
    alarm_indices: list[int] = []
    for index, row in enumerate(values):
        for feature, value in enumerate(row):
            detectors[feature].update(float(value))
            if detectors[feature].drift_detected:
                alarm_indices.append(index)
    return sorted(set(alarm_indices))


def run_ks(X: np.ndarray, config: DetectorConfig) -> list[int]:
    """Compare fixed baseline and disjoint current windows using alpha spending.

    The initial reference is kept fixed. Current windows do not overlap because
    the configured step equals their length. Repeated looks and two features
    share a family-wise alpha budget through a summable Bonferroni allocation.
    """
    values = _validate_X(X)
    reference_size = config.ks_reference_window
    current_size = config.ks_current_window
    step = config.ks_step
    if min(reference_size, current_size, step) <= 0:
        raise ValueError("KS window sizes and step must be positive")
    if step < current_size:
        raise ValueError("KS current windows must not overlap; set step >= current_window")
    if len(values) < reference_size + current_size:
        return []

    reference = values[:reference_size]
    alarms: list[int] = []
    look = 0
    for start in range(reference_size, len(values) - current_size + 1, step):
        look += 1
        current = values[start : start + current_size]
        alpha_look = config.ks_family_alpha / (2 * look * (look + 1))
        for feature in range(2):
            p_value = ks_2samp(reference[:, feature], current[:, feature], method="auto").pvalue
            if p_value <= alpha_look:
                alarms.append(start + current_size - 1)
    return sorted(set(alarms))


def run_all_detectors(X: np.ndarray, config: DetectorConfig) -> dict[str, list[int]]:
    """Run detectors with X as their sole observation input."""
    return {
        "ADWIN": run_adwin(X, config),
        "Page-Hinkley": run_page_hinkley(X, config),
        "KS": run_ks(X, config),
    }
